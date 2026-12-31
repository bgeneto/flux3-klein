// Command gateway is the public face of a single-GPU sd-server: it authenticates,
// validates and normalises requests, runs one job at a time, speaks the OpenAI
// Images API and never exposes upstream details to clients.
package main

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const keyPath = "/run/secrets/api_key"

// sd-server answers 403 to any Host other than an IP, localhost or its listen address.
const upstreamHost = "localhost"

const (
	maxJSON        = 128 << 10
	maxBody        = 24 << 20 // multipart, or JSON edit, request
	maxImage       = 12 << 20 // one reference file
	maxResponse    = 96 << 20
	maxField       = 16000
	maxInputPixels = 16 << 20
	minInputSide   = 64
	minSide        = 256
	maxSide        = 4096
	maxSeed        = 1<<53 - 1
	maxN           = 10
	maxPartials    = 3
	steps          = 16  // of the model, to space previews
	pixelsPerToken = 256 // for usage
	maxUploads     = 8
	writeGrace     = 60 * time.Second // to deliver a finished result
	shutdownGrace  = 40 * time.Second

	statusClientGone = 499 // only logged
)

const (
	modelID      = "flux3-klein"
	modelAlias   = "sd-cpp-local"
	modelCreated = 1767139200
)

type gateway struct {
	key, upstream string
	pixels, refs  int
	timeout       time.Duration // JOB_TIMEOUT, per image
	slot          chan struct{} // the GPU
	uploads       chan struct{} // request bodies held in memory
	client        *http.Client
	defaultSize   string         // for generations without a size
	jobs          sync.WaitGroup // goroutines owning the slot
	poll          time.Duration  // between job status requests
	cleanup       time.Duration  // to see a cancelled job end
	heartbeat     time.Duration  // of silence in a stream
}

func newGateway(key, upstream string, pixels, refs int, timeout time.Duration) *gateway {
	return &gateway{
		key: key, upstream: strings.TrimRight(upstream, "/"), pixels: pixels, refs: refs, timeout: timeout,
		slot: make(chan struct{}, 1), uploads: make(chan struct{}, maxUploads), defaultSize: "1024x1024",
		client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
		poll:   100 * time.Millisecond, cleanup: 60 * time.Second, heartbeat: 15 * time.Second,
	}
}

func envInt(name string, def, min, max int) int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < min || n > max {
		log.Fatalf("invalid %s", name)
	}
	return n
}

// ---------- handlers ----------

func acquire(sem chan struct{}) bool {
	select {
	case sem <- struct{}{}:
		return true
	default:
		return false
	}
}

func (g *gateway) image(w *recorder, r *http.Request, edit bool) {
	if !acquire(g.uploads) {
		fail(w, http.StatusTooManyRequests, "too many concurrent uploads")
		return
	}
	uploading := true
	uploaded := func() {
		if uploading {
			<-g.uploads
			uploading = false
		}
	}
	defer uploaded()
	// MaxBytesReader needs the server's own ResponseWriter to close the connection.
	j, err := g.parse(w.ResponseWriter, r, edit)
	// WriteTimeout counts from the headers; a slow upload must not use up the
	// time for the answer.
	wait := g.timeout
	if err == nil {
		wait *= time.Duration(j.n)
	}
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(wait + writeGrace))
	if err != nil {
		uploaded()
		failErr(w, err)
		return
	}
	if !acquire(g.slot) {
		uploaded()
		fail(w, http.StatusTooManyRequests, "GPU busy")
		return
	}
	busy := true
	release := func() {
		if busy {
			<-g.slot
			busy = false
		}
	}
	defer release() // also covers a panic while decoding
	body, err := build(j)
	uploaded()
	if err != nil {
		release()
		failErr(w, err)
		return
	}

	run := g.start(w.Header().Get("X-Request-Id"), j, body)
	busy = false      // the slot is the job's now
	defer run.abort() // cancels the job if the client left early
	if j.stream {
		g.stream(w, r, j, run)
		return
	}
	select {
	case out := <-run.done:
		// This only bounds how long the result is held.
		_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(writeGrace))
		if out.err != nil {
			failErr(w, out.err)
			return
		}
		respond(w, j, out.images)
	case <-r.Context().Done():
		w.status = statusClientGone
	}
}

func (g *gateway) auth(r *http.Request) bool {
	token := r.Header.Get("X-Api-Key")
	if a := r.Header.Get("Authorization"); len(a) >= 7 && strings.EqualFold(a[:7], "Bearer ") {
		token = a[7:]
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(g.key)) == 1
}

// health asks sd-server, not the gateway's own model list, whether it is up.
func (g *gateway) health(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	res, err := g.request(ctx, http.MethodGet, "/v1/models", nil)
	if err == nil {
		res.Body.Close()
	}
	if err != nil || res.StatusCode != http.StatusOK {
		fail(w, http.StatusServiceUnavailable, "inference unavailable")
		return
	}
	_, _ = io.WriteString(w, "ok\n")
}

type model struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// models answers for the one model, without asking upstream: it has its own names.
func models(w http.ResponseWriter, path string) {
	it := model{modelID, "model", modelCreated, "black-forest-labs"}
	var v any = it
	switch name := strings.TrimPrefix(path, "/v1/models"); name {
	case "":
		v = struct {
			Object string  `json:"object"`
			Data   []model `json:"data"`
		}{"list", []model{it}}
	case "/" + modelID, "/" + modelAlias:
	default:
		failErr(w, noModel(name[1:]))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (g *gateway) route(w *recorder, r *http.Request) {
	path := r.URL.Path
	if path == "/healthz" && r.Method == http.MethodGet {
		g.health(w, r)
		return
	}
	listing := path == "/v1/models" || strings.HasPrefix(path, "/v1/models/")
	if !listing && path != "/v1/images/generations" && path != "/v1/images/edits" {
		fail(w, http.StatusNotFound, "not found")
		return
	}
	if !g.auth(r) {
		w.Header().Set("WWW-Authenticate", "Bearer")
		fail(w, http.StatusUnauthorized, "invalid API key")
		return
	}
	if r.URL.RawQuery != "" {
		fail(w, http.StatusBadRequest, "query parameters unsupported")
		return
	}
	method := http.MethodPost
	if listing {
		method = http.MethodGet
	}
	if r.Method != method {
		fail(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if listing {
		models(w, path)
		return
	}
	g.image(w, r, path == "/v1/images/edits")
}

// recorder notes what was sent, for the request log.
type recorder struct {
	http.ResponseWriter
	status, bytes int
}

func (w *recorder) WriteHeader(status int) {
	w.status = status
	w.ResponseWriter.WriteHeader(status)
}

func (w *recorder) Write(b []byte) (int, error) {
	n, err := w.ResponseWriter.Write(b)
	w.bytes += n
	return n, err
}

func (w *recorder) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	var b [8]byte
	_, _ = rand.Read(b[:])
	id := hex.EncodeToString(b[:])
	w.Header().Set("X-Request-Id", id)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	rec := &recorder{ResponseWriter: w, status: http.StatusOK}
	defer func() {
		if r.URL.Path == "/healthz" && rec.status == http.StatusOK {
			return
		}
		log.Printf("id=%s method=%.16q path=%.64q status=%d duration=%s bytes=%d",
			id, r.Method, r.URL.Path, rec.status, time.Since(start).Round(time.Millisecond), rec.bytes)
	}()
	g.route(rec, r)
}

// ---------- process ----------

func (g *gateway) server() *http.Server {
	return &http.Server{
		Addr: ":8080", Handler: g, MaxHeaderBytes: 16384,
		ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 120 * time.Second, // slow uplinks; uploads do not hold the GPU
		WriteTimeout: g.timeout + 45*time.Second, IdleTimeout: 30 * time.Second,
	}
}

// serve runs srv until ctx ends, then lets in-flight requests finish, and jobs
// still being cancelled end.
func serve(ctx context.Context, srv *http.Server, ln net.Listener, grace time.Duration) error {
	failed := make(chan error, 1)
	go func() { failed <- srv.Serve(ln) }()
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	log.Print("shutting down")
	wait, cancel := context.WithTimeout(context.Background(), grace)
	defer cancel()
	if err := srv.Shutdown(wait); err != nil {
		log.Printf("shutdown: %v", err)
		return nil // out of time
	}
	if g, ok := srv.Handler.(*gateway); ok { // no handler is left to start a job
		idle := make(chan struct{})
		go func() { g.jobs.Wait(); close(idle) }()
		select {
		case <-idle:
		case <-wait.Done():
		}
	}
	return nil
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "health" {
		c := http.Client{Timeout: 6 * time.Second}
		r, err := c.Get("http://127.0.0.1:8080/healthz")
		if err != nil {
			os.Exit(1)
		}
		r.Body.Close()
		if r.StatusCode != http.StatusOK {
			os.Exit(1)
		}
		return
	}
	b, err := os.ReadFile(keyPath)
	if err != nil {
		log.Fatal("cannot read API key")
	}
	key := strings.TrimSpace(string(b))
	if len(key) < 32 || strings.ContainsAny(key, "\r\n \t") {
		log.Fatal("invalid API key")
	}
	upstream := os.Getenv("UPSTREAM")
	if upstream == "" {
		upstream = "http://inference:8368"
	}
	g := newGateway(key, upstream,
		envInt("MAX_PIXELS", 1572864, 65536, 16777216),
		envInt("MAX_REFS", 2, 1, 10),
		time.Duration(envInt("JOB_TIMEOUT", 300, 30, 3600))*time.Second)
	if s := os.Getenv("DEFAULT_SIZE"); s != "" {
		if _, _, ok := g.parseSize(s); !ok {
			log.Fatal("invalid DEFAULT_SIZE: must be WIDTHxHEIGHT, multiples of 16, within MAX_PIXELS")
		}
		g.defaultSize = s
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	srv := g.server()
	ln, err := net.Listen("tcp", srv.Addr)
	if err != nil {
		log.Fatal(err)
	}
	log.Print("FLUX gateway listening on :8080")
	if err := serve(ctx, srv, ln, shutdownGrace); err != nil {
		log.Fatal(err)
	}
}
