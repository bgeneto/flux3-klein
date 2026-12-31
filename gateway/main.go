// Command gateway is the public face of a single-GPU sd-server: it authenticates,
// validates and normalises requests, runs one job at a time and never exposes
// upstream details to clients.
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"io"
	"log"
	"math"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

const keyPath = "/run/secrets/api_key"

// sd-server answers 403 to any Host other than an IP, localhost or its listen address.
const upstreamHost = "localhost"

const (
	maxJSON        = 128 << 10
	maxBody        = 24 << 20 // multipart request
	maxImage       = 12 << 20 // one reference file
	maxResponse    = 64 << 20
	maxField       = 16000
	maxInputPixels = 16 << 20
	minInputSide   = 64
	minSide        = 256
	maxSide        = 4096
	maxSeed        = 1<<53 - 1
	maxUploads     = 8
	writeGrace     = 60 * time.Second // to deliver a finished result
	shutdownGrace  = 40 * time.Second
)

type gateway struct {
	key, upstream string
	pixels, refs  int
	timeout       time.Duration // JOB_TIMEOUT
	slot          chan struct{} // the GPU
	uploads       chan struct{} // request bodies held in memory
	client        *http.Client
	defaultSize   string // for generations without a size
}

func newGateway(key, upstream string, pixels, refs int, timeout time.Duration) *gateway {
	return &gateway{
		key: key, upstream: strings.TrimRight(upstream, "/"), pixels: pixels, refs: refs, timeout: timeout,
		slot: make(chan struct{}, 1), uploads: make(chan struct{}, maxUploads), defaultSize: "1024x1024",
		client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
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

// ---------- errors ----------

type apiError struct {
	status int
	msg    string
}

func (e apiError) Error() string { return e.msg }

func bad(format string, args ...any) error {
	return apiError{http.StatusBadRequest, fmt.Sprintf(format, args...)}
}

func tooLarge(msg string) error { return apiError{http.StatusRequestEntityTooLarge, msg} }

// readError tells an oversize body apart from a broken one.
func readError(err error, msg string) error {
	var limit *http.MaxBytesError
	if errors.As(err, &limit) {
		return tooLarge("request body too large")
	}
	return bad("%s", msg)
}

func fail(w http.ResponseWriter, status int, msg string) {
	kind := "invalid_request_error"
	switch {
	case status == http.StatusTooManyRequests:
		kind = "rate_limit_error"
		w.Header().Set("Retry-After", "5")
	case status >= 500:
		kind = "server_error"
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": msg, "type": kind}})
}

func failErr(w http.ResponseWriter, err error) {
	var e apiError
	if !errors.As(err, &e) {
		e = apiError{http.StatusInternalServerError, "internal error"}
	}
	fail(w, e.status, e.msg)
}

// ---------- request parsing (cheap: runs before the GPU slot is taken) ----------

type job struct {
	prompt, size, format string
	seed                 string // canonical decimal, "" if not given
	refs                 []ref
}

type ref struct {
	data             []byte
	format           string // "png" or "jpeg"
	w, h             int    // as stored
	orientation      int    // EXIF, 1-8
	targetW, targetH int    // after orientation and resampling
}

func ignoredField(name string) bool {
	switch name {
	case "quality", "style", "user", "background", "moderation":
		return true
	}
	return false
}

func knownField(name string) bool {
	switch name {
	case "prompt", "model", "n", "size", "output_format", "response_format", "seed", "stream":
		return true
	}
	return ignoredField(name)
}

func unsupported(name string) error { return bad("unsupported field %.64q", name) }

// readJSON flattens a generation request into the same field map multipart gives.
func readJSON(w http.ResponseWriter, r *http.Request) (map[string]string, error) {
	if ct, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); ct != "application/json" {
		return nil, bad("expected application/json")
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxJSON))
	if err != nil {
		return nil, readError(err, "could not read request body")
	}
	if !utf8.Valid(data) {
		return nil, bad("request body, including prompt, must be valid UTF-8")
	}
	// Unmarshal syntax-checks the whole input, trailing data included, before
	// building anything; RawMessage keeps values unexpanded.
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil || raw == nil {
		return nil, bad("request body must be a single JSON object")
	}
	fields := map[string]string{}
	for name, v := range raw {
		if !knownField(name) {
			return nil, unsupported(name)
		}
		if ignoredField(name) || string(v) == "null" {
			continue
		}
		switch name {
		case "n", "seed", "stream": // keep the literal, so strings are rejected
			fields[name] = string(v)
		default:
			var s string
			if json.Unmarshal(v, &s) != nil {
				return nil, bad("field %q must be a string", name)
			}
			fields[name] = s
		}
	}
	return fields, nil
}

func (g *gateway) readMultipart(w http.ResponseWriter, r *http.Request) (map[string]string, []ref, error) {
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	mr, err := r.MultipartReader()
	if err != nil {
		return nil, nil, bad("expected multipart/form-data")
	}
	fields := map[string]string{}
	var refs []ref
	for {
		p, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, readError(err, "invalid multipart body")
		}
		name := p.FormName()
		if name == "image" || name == "image[]" {
			if len(refs) == g.refs {
				return nil, nil, bad("too many reference images (maximum %d)", g.refs)
			}
			data, err := io.ReadAll(io.LimitReader(p, maxImage+1))
			if err != nil {
				return nil, nil, readError(err, "invalid multipart body")
			}
			if len(data) > maxImage {
				return nil, nil, tooLarge("image larger than 12 MiB")
			}
			refs = append(refs, ref{data: data})
			continue
		}
		if !knownField(name) {
			return nil, nil, unsupported(name)
		}
		if _, dup := fields[name]; dup {
			return nil, nil, bad("duplicate field %q", name)
		}
		data, err := io.ReadAll(io.LimitReader(p, maxField+1))
		if err != nil {
			return nil, nil, readError(err, "invalid multipart body")
		}
		if len(data) > maxField {
			return nil, nil, bad("field %q is too long", name)
		}
		fields[name] = string(data)
	}
	// The cap also covers anything after the closing boundary.
	if _, err := io.Copy(io.Discard, r.Body); err != nil {
		return nil, nil, readError(err, "invalid multipart body")
	}
	return fields, refs, nil
}

func digits(s string) (uint64, bool) {
	n, err := strconv.ParseUint(s, 10, 64) // no sign, space or separator
	return n, err == nil
}

// parseSize checks an output size and returns it in canonical form.
func (g *gateway) parseSize(s string) (string, bool) {
	a, b, found := strings.Cut(s, "x")
	w, okW := digits(a)
	h, okH := digits(b)
	valid := func(v uint64) bool { return v >= minSide && v <= maxSide && v%16 == 0 }
	if !found || !okW || !okH || !valid(w) || !valid(h) || w*h > uint64(g.pixels) {
		return "", false
	}
	return fmt.Sprintf("%dx%d", w, h), true
}

// promptOK rejects the markup sd-server interprets inside prompts.
func promptOK(s string) bool {
	low := strings.ToLower(s)
	return strings.TrimSpace(s) != "" && len(s) <= maxField &&
		!strings.Contains(low, "sd_cpp_extra_args") && !strings.Contains(low, "<image:") && !strings.Contains(low, "<lora:")
}

// parse validates a whole request without decoding any pixels.
func (g *gateway) parse(w http.ResponseWriter, r *http.Request, edit bool) (*job, error) {
	var fields map[string]string
	j := &job{}
	var err error
	if edit {
		fields, j.refs, err = g.readMultipart(w, r)
	} else {
		fields, err = readJSON(w, r)
	}
	if err != nil {
		return nil, err
	}

	j.prompt = fields["prompt"]
	if !utf8.ValidString(j.prompt) {
		return nil, bad("prompt must be valid UTF-8")
	}
	if !promptOK(j.prompt) {
		return nil, bad("invalid prompt: required, at most %d bytes, without <sd_cpp_extra_args>, <image: or <lora: markup", maxField)
	}
	if m := fields["model"]; m != "" && m != "sd-cpp-local" && m != "flux3-klein" {
		return nil, bad("unknown model")
	}
	if n, ok := fields["n"]; ok && n != "1" && !(edit && n == "") {
		return nil, bad("n must be 1")
	}
	if s := fields["stream"]; s != "" && s != "false" {
		return nil, bad("stream is not supported; it must be false")
	}
	if f := fields["response_format"]; f != "" && f != "b64_json" {
		return nil, bad("response_format must be b64_json")
	}
	switch j.format = fields["output_format"]; j.format {
	case "":
		j.format = "png"
	case "png", "jpeg":
	default:
		return nil, bad("output_format must be png or jpeg")
	}
	if s := fields["seed"]; s != "" {
		n, ok := digits(s)
		if !ok || n > maxSeed {
			return nil, bad("seed must be an integer from 0 to %d", uint64(maxSeed))
		}
		j.seed = strconv.FormatUint(n, 10)
	}

	if edit {
		if len(j.refs) == 0 {
			return nil, bad("at least one image is required")
		}
		for i := range j.refs {
			if err := g.inspect(&j.refs[i]); err != nil {
				return nil, err
			}
		}
	}
	size := fields["size"]
	if size == "" || size == "auto" {
		if edit {
			size = fmt.Sprintf("%dx%d", j.refs[0].targetW, j.refs[0].targetH)
		} else {
			size = g.defaultSize
		}
	}
	var ok bool
	if j.size, ok = g.parseSize(size); !ok {
		return nil, bad("size must be WIDTHxHEIGHT, multiples of 16 from %d to %d per side, at most %d pixels", minSide, maxSide, g.pixels)
	}
	return j, nil
}

// inspect reads an image header and decides the dimensions it will be sent at.
func (g *gateway) inspect(f *ref) error {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(f.data))
	if err != nil || (format != "png" && format != "jpeg") {
		return bad("reference must be a PNG or JPEG image")
	}
	w, h := cfg.Width, cfg.Height
	if w < minInputSide || h < minInputSide {
		return bad("reference sides must be at least %d pixels", minInputSide)
	}
	if w > maxInputPixels || h > maxInputPixels || int64(w)*int64(h) > maxInputPixels {
		return tooLarge("reference image exceeds 16 megapixels")
	}
	f.format, f.w, f.h, f.orientation = format, w, h, 1
	if format == "jpeg" {
		f.orientation = exifOrientation(f.data)
	}
	if f.orientation >= 5 {
		w, h = h, w
	}
	var ok bool
	if f.targetW, f.targetH, ok = fit(w, h, g.pixels); !ok {
		return bad("image aspect ratio too extreme: long side at most %.3g times the short side", float64(longest(g.pixels))/minSide)
	}
	return nil
}

// longest is the longest side an image may have while the other is minSide.
func longest(pixels int) int { return min(maxSide, pixels/minSide/16*16) }

// fit picks multiple-of-16 dimensions within the limits, close to w x h (or to
// the nearest allowed scale of it). It trades 1% of aspect ratio for 10% of
// area. A size that already conforms is returned unchanged.
func fit(w, h, pixels int) (int, int, bool) {
	long := longest(pixels)
	if max(w, h)*minSide > min(w, h)*long {
		return 0, 0, false
	}
	scale := min(1, math.Sqrt(float64(pixels)/float64(w*h)))
	scale = max(scale, minSide/float64(min(w, h)))
	area := min(float64(pixels), scale*scale*float64(w*h))
	ratio := float64(w) / float64(h)
	bw, bh, best := 0, 0, math.Inf(1)
	for tw := minSide; tw <= long; tw += 16 {
		down := int(float64(tw)/ratio) / 16 * 16
		for _, th := range [2]int{down, down + 16} {
			if th < minSide || th > maxSide || tw*th > pixels {
				continue
			}
			score := 10*math.Abs(math.Log(float64(tw)/float64(th)/ratio)) + math.Abs(math.Log(float64(tw*th)/area))
			if score < best {
				bw, bh, best = tw, th, score
			}
		}
	}
	return bw, bh, bw != 0
}

// exifOrientation returns a JPEG's EXIF orientation, or 1 if absent or malformed.
func exifOrientation(b []byte) int {
	if len(b) < 2 || b[0] != 0xff || b[1] != 0xd8 {
		return 1
	}
	for i := 2; i+4 <= len(b) && b[i] == 0xff; {
		marker := b[i+1]
		switch {
		case marker == 0xff: // fill byte
			i++
			continue
		case marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7): // no payload
			i += 2
			continue
		case marker == 0xda || marker == 0xd9: // image data: no more headers
			return 1
		}
		n := int(binary.BigEndian.Uint16(b[i+2:]))
		if n < 2 || i+2+n > len(b) {
			return 1
		}
		if seg := b[i+4 : i+2+n]; marker == 0xe1 && len(seg) >= 14 && string(seg[:6]) == "Exif\x00\x00" {
			return tiffOrientation(seg[6:])
		}
		i += 2 + n
	}
	return 1
}

func tiffOrientation(t []byte) int { // len(t) >= 8
	var order binary.ByteOrder = binary.BigEndian
	switch string(t[:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
	default:
		return 1
	}
	off := int64(order.Uint32(t[4:]))
	if order.Uint16(t[2:]) != 42 || off < 8 || off > int64(len(t)-2) {
		return 1
	}
	count := int(order.Uint16(t[off:]))
	for i, p := 0, int(off)+2; i < count && p+12 <= len(t); i, p = i+1, p+12 {
		if order.Uint16(t[p:]) == 0x0112 {
			if v := int(order.Uint16(t[p+8:])); v >= 1 && v <= 8 {
				return v
			}
			return 1
		}
	}
	return 1
}

// ---------- pixels (runs while holding the GPU slot, one image at a time) ----------

// normalise returns the bytes to send upstream: the original file if it already
// conforms, otherwise an upright, resized PNG. Either way it is fully decoded,
// which rejects corrupt and truncated files.
func normalise(f ref) ([]byte, string, error) {
	img, _, err := image.Decode(bytes.NewReader(f.data))
	if err != nil || img.Bounds().Dx() != f.w || img.Bounds().Dy() != f.h {
		return nil, "", bad("invalid or corrupt image")
	}
	w, h := f.targetW, f.targetH
	if f.orientation >= 5 {
		w, h = h, w
	}
	if f.orientation == 1 && w == f.w && h == f.h {
		if f.format == "jpeg" {
			return f.data, "jpg", nil
		}
		return f.data, "png", nil
	}
	var out bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	if err := enc.Encode(&out, orient(resize(img, w, h), f.orientation)); err != nil {
		return nil, "", err
	}
	return out.Bytes(), "png", nil
}

// tap lists the source pixels (from at) and weights making one output pixel.
type tap struct {
	at int
	w  []float32
}

// taps averages the covered area when shrinking and interpolates otherwise.
func taps(src, dst int) []tap {
	out := make([]tap, dst)
	scale := float64(src) / float64(dst)
	for i := range out {
		if dst < src {
			lo, hi := float64(i)*scale, float64(i+1)*scale
			t := tap{at: int(lo)}
			for s := t.at; s < src && float64(s) < hi; s++ {
				t.w = append(t.w, float32((min(hi, float64(s+1))-max(lo, float64(s)))/scale))
			}
			out[i] = t
			continue
		}
		c := max(0, min((float64(i)+0.5)*scale-0.5, float64(src-1)))
		at := int(c)
		if frac := float32(c - float64(at)); frac > 0 {
			out[i] = tap{at, []float32{1 - frac, frac}}
		} else {
			out[i] = tap{at, []float32{1}}
		}
	}
	return out
}

// resize filters in premultiplied alpha, so transparent pixels do not bleed
// their colour. It converts one source row at a time to keep memory low.
func resize(img image.Image, w, h int) *image.RGBA {
	b := img.Bounds()
	xs, ys := taps(b.Dx(), w), taps(b.Dy(), h)
	row := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
	line, sum := make([]float32, w*4), make([]float32, w*4)
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	have := -1 // source row currently in line
	for y, ty := range ys {
		clear(sum)
		for k, wy := range ty.w {
			if sy := ty.at + k; sy != have {
				draw.Draw(row, row.Rect, img, image.Pt(b.Min.X, b.Min.Y+sy), draw.Src)
				for x, tx := range xs {
					var r, g, bl, a float32
					for i, wx := range tx.w {
						p := row.Pix[(tx.at+i)*4:]
						r, g, bl, a = r+wx*float32(p[0]), g+wx*float32(p[1]), bl+wx*float32(p[2]), a+wx*float32(p[3])
					}
					line[x*4], line[x*4+1], line[x*4+2], line[x*4+3] = r, g, bl, a
				}
				have = sy
			}
			for i, v := range line {
				sum[i] += wy * v
			}
		}
		dst := out.Pix[y*out.Stride:]
		for i, v := range sum {
			dst[i] = uint8(min(v+0.5, 255))
		}
	}
	return out
}

// orient applies an EXIF orientation so the result is upright.
func orient(src *image.RGBA, o int) *image.RGBA {
	if o <= 1 || o > 8 {
		return src
	}
	w, h := src.Rect.Dx(), src.Rect.Dy()
	dw, dh := w, h
	if o >= 5 {
		dw, dh = h, w
	}
	dst := image.NewRGBA(image.Rect(0, 0, dw, dh))
	for y := range dh {
		for x := range dw {
			var sx, sy int
			switch o {
			case 2:
				sx, sy = w-1-x, y
			case 3:
				sx, sy = w-1-x, h-1-y
			case 4:
				sx, sy = x, h-1-y
			case 5:
				sx, sy = y, x
			case 6:
				sx, sy = y, h-1-x
			case 7:
				sx, sy = w-1-y, h-1-x
			case 8:
				sx, sy = w-1-y, x
			}
			copy(dst.Pix[y*dst.Stride+x*4:][:4], src.Pix[sy*src.Stride+sx*4:][:4])
		}
	}
	return dst
}

// ---------- upstream ----------

// build encodes the upstream request, releasing each original file as it goes.
func build(j *job) ([]byte, string, error) {
	prompt := j.prompt
	if j.seed != "" { // sd-server only reads a seed from inside the prompt
		prompt += `<sd_cpp_extra_args>{"seed":` + j.seed + `}</sd_cpp_extra_args>`
	}
	if j.refs == nil {
		b, err := json.Marshal(struct {
			Prompt string `json:"prompt"`
			N      int    `json:"n"`
			Size   string `json:"size"`
			Format string `json:"output_format"`
		}{prompt, 1, j.size, j.format})
		return b, "application/json", err
	}
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for i := range j.refs {
		data, ext, err := normalise(j.refs[i])
		if err != nil {
			return nil, "", err
		}
		j.refs[i].data = nil
		buf.Grow(len(data) + 1024)
		part, err := mw.CreateFormFile("image[]", fmt.Sprintf("ref%d.%s", i+1, ext))
		if err != nil {
			return nil, "", err
		}
		if _, err := part.Write(data); err != nil {
			return nil, "", err
		}
	}
	for _, f := range [][2]string{{"prompt", prompt}, {"size", j.size}, {"n", "1"}, {"output_format", j.format}} {
		if err := mw.WriteField(f[0], f[1]); err != nil {
			return nil, "", err
		}
	}
	if err := mw.Close(); err != nil {
		return nil, "", err
	}
	return buf.Bytes(), mw.FormDataContentType(), nil
}

func (g *gateway) request(ctx context.Context, method, path string, body []byte, ct string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, g.upstream+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Host = upstreamHost
	req.Header.Set("Authorization", "Bearer "+g.key)
	if ct != "" {
		req.Header.Set("Content-Type", ct)
	}
	return g.client.Do(req)
}

// result is what the client will be told: a complete, valid upstream body, or an
// error that carries nothing from upstream.
type result struct {
	status int
	body   []byte
	msg    string
}

// call buffers the whole upstream response. Details of failures are only logged;
// secret (the prompt) is redacted in case upstream echoes it.
func (g *gateway) call(ctx context.Context, id, method, path string, body []byte, ct, secret string) result {
	broken := func(format string, args ...any) result {
		log.Printf("id=%s upstream error: "+format, append([]any{id}, args...)...)
		return result{status: http.StatusBadGateway, msg: "inference failed"}
	}
	res, err := g.request(ctx, method, path, body, ct)
	if err != nil {
		return broken("%v", err)
	}
	defer res.Body.Close()
	var buf bytes.Buffer
	if n := res.ContentLength; n > 0 && n <= maxResponse {
		buf.Grow(int(n) + bytes.MinRead)
	}
	_, err = buf.ReadFrom(io.LimitReader(res.Body, maxResponse+1))
	data := buf.Bytes()
	if res.StatusCode != http.StatusOK {
		detail := string(data)
		if secret != "" {
			quoted, _ := json.Marshal(secret)
			detail = strings.NewReplacer(secret, "[prompt]", strings.Trim(string(quoted), `"`), "[prompt]").Replace(detail)
		}
		r := broken("status=%d body=%.300q", res.StatusCode, detail)
		if res.StatusCode == http.StatusTooManyRequests {
			r.status, r.msg = res.StatusCode, "inference server busy"
		}
		return r
	}
	switch {
	case err != nil:
		return broken("incomplete response: %v", err)
	case len(data) > maxResponse:
		return broken("response larger than %d bytes", maxResponse)
	case !json.Valid(data):
		return broken("response is not valid JSON (%d bytes)", len(data))
	}
	return result{status: http.StatusOK, body: data}
}

func send(w http.ResponseWriter, r result) {
	// The slot is already free; this only bounds how long the result is held.
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(writeGrace))
	if r.status != http.StatusOK {
		fail(w, r.status, r.msg)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(r.body)))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(r.body)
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

func (g *gateway) image(w *recorder, r *http.Request, path string) {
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
	j, err := g.parse(w.ResponseWriter, r, path == "/v1/images/edits")
	// WriteTimeout counts from the headers; a slow upload must not use up the
	// time for the answer.
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(g.timeout + writeGrace))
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
	body, ct, err := build(j)
	uploaded()
	if err != nil {
		release()
		failErr(w, err)
		return
	}

	// From here the slot belongs to the upstream call. sd-server cannot cancel a
	// job, so neither a gone client nor JOB_TIMEOUT frees the GPU; only its
	// answer does, or the hard bound of twice the timeout.
	busy = false
	done := make(chan result, 1)
	id, prompt, timeout := w.Header().Get("X-Request-Id"), j.prompt, g.timeout
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*timeout)
		defer cancel()
		res := g.call(ctx, id, http.MethodPost, path, body, ct, prompt)
		<-g.slot
		done <- res
	}()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case res := <-done:
		send(w, res)
	case <-timer.C:
		fail(w, http.StatusGatewayTimeout, "inference timed out")
	case <-r.Context().Done():
		w.status = 499 // client closed the request
	}
}

func (g *gateway) auth(r *http.Request) bool {
	token := r.Header.Get("X-Api-Key")
	if a := r.Header.Get("Authorization"); len(a) >= 7 && strings.EqualFold(a[:7], "Bearer ") {
		token = a[7:]
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(g.key)) == 1
}

func (g *gateway) health(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	res, err := g.request(ctx, http.MethodGet, "/v1/models", nil, "")
	if err == nil {
		res.Body.Close()
	}
	if err != nil || res.StatusCode != http.StatusOK {
		fail(w, http.StatusServiceUnavailable, "inference unavailable")
		return
	}
	_, _ = io.WriteString(w, "ok\n")
}

func (g *gateway) route(w *recorder, r *http.Request) {
	path := r.URL.Path
	if path == "/healthz" && r.Method == http.MethodGet {
		g.health(w, r)
		return
	}
	if path != "/v1/models" && path != "/v1/images/generations" && path != "/v1/images/edits" {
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
	if path == "/v1/models" {
		method = http.MethodGet
	}
	if r.Method != method {
		fail(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if method == http.MethodPost {
		g.image(w, r, path)
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), g.timeout)
	defer cancel()
	send(w, g.call(ctx, w.Header().Get("X-Request-Id"), method, path, nil, "", ""))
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

// serve runs srv until ctx ends, then lets in-flight requests finish.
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
		var ok bool
		if g.defaultSize, ok = g.parseSize(s); !ok {
			log.Fatal("invalid DEFAULT_SIZE: must be WIDTHxHEIGHT, multiples of 16, within MAX_PIXELS")
		}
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
