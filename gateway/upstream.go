package main

// The sd-server side: its async job API and ownership of the GPU slot.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// imgGen is the body of POST /sdcpp/v1/img_gen. Omitted fields keep the server's
// configured defaults. []byte is sent as base64.
type imgGen struct {
	Prompt            string   `json:"prompt"`
	Width             int      `json:"width"`
	Height            int      `json:"height"`
	Seed              *uint64  `json:"seed,omitempty"`
	BatchCount        int      `json:"batch_count"`
	OutputFormat      string   `json:"output_format"`
	OutputCompression int      `json:"output_compression"`
	EmbedMetadata     bool     `json:"embed_image_metadata"`
	RefImages         [][]byte `json:"ref_images,omitempty"`
	InitImage         []byte   `json:"init_image,omitempty"`
	MaskImage         []byte   `json:"mask_image,omitempty"`
	Strength          float64  `json:"strength,omitempty"`
	CacheMode         string   `json:"cache_mode,omitempty"`
	CacheOption       *string  `json:"cache_option,omitempty"`
	Preview           string   `json:"preview,omitempty"`
	PreviewInterval   int      `json:"preview_interval,omitempty"`
}

// build decodes and resizes the images and encodes the upstream request,
// releasing each original file as it goes. It runs while holding the slot.
func build(j *job) ([]byte, error) {
	req := imgGen{Prompt: j.prompt, Width: j.width, Height: j.height, Seed: j.seed, BatchCount: j.n,
		OutputFormat: j.format, OutputCompression: j.compression, CacheMode: j.cacheMode}
	if j.cacheMode == "spectrum" {
		req.CacheOption = new(string) // not the options configured for another mode
	}
	if j.partials > 0 {
		req.Preview, req.PreviewInterval = "vae", steps/(j.partials+1)
	}
	param := "image"
	for i := range j.refs {
		f := j.refs[i]
		img, err := decode(f, param)
		if err != nil {
			return nil, err
		}
		data := f.data
		if !f.conforms() {
			if data, err = encodePNG(upright(img, f.targetW, f.targetH, f.orientation)); err != nil {
				return nil, err
			}
		}
		if i == 0 && j.mask != nil { // inpainting starts from the first image at the output size
			req.InitImage = data
			if j.width != f.targetW || j.height != f.targetH {
				if req.InitImage, err = encodePNG(upright(img, j.width, j.height, f.orientation)); err != nil {
					return nil, err
				}
			}
		}
		j.refs[i].data = nil
		req.RefImages = append(req.RefImages, data)
	}
	if j.mask != nil {
		var err error
		if req.MaskImage, err = maskPNG(*j.mask, j.refs[0].orientation, j.width, j.height); err != nil {
			return nil, err
		}
		j.mask.data, req.Strength = nil, 1
	}
	return json.Marshal(req)
}

func (g *gateway) request(ctx context.Context, method, path string, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, g.upstream+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Host = upstreamHost
	req.Header.Set("Authorization", "Bearer "+g.key)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	return g.client.Do(req)
}

// exchange sends one request and reads the whole answer.
func (g *gateway) exchange(ctx context.Context, method, path string, body []byte) (int, []byte, error) {
	res, err := g.request(ctx, method, path, body)
	if err != nil {
		return 0, nil, err
	}
	defer res.Body.Close()
	var buf bytes.Buffer
	if n := res.ContentLength; n > 0 && n <= maxResponse {
		buf.Grow(int(n) + bytes.MinRead)
	}
	if _, err := buf.ReadFrom(io.LimitReader(res.Body, maxResponse+1)); err != nil {
		return 0, nil, fmt.Errorf("incomplete response (status %d): %w", res.StatusCode, err)
	}
	if buf.Len() > maxResponse {
		return 0, nil, fmt.Errorf("response larger than %d bytes", maxResponse)
	}
	return res.StatusCode, buf.Bytes(), nil
}

// redact prepares upstream detail for the log: short, and without the prompt in
// case upstream echoes it.
func (g *gateway) redact(detail []byte, prompt string) string {
	quoted, _ := json.Marshal(prompt)
	s := strings.NewReplacer(prompt, "[prompt]", strings.Trim(string(quoted), `"`), "[prompt]", g.key, "[key]").Replace(string(detail))
	return fmt.Sprintf("%.300q", s)
}

var (
	errInference = apiError{status: http.StatusBadGateway, msg: "inference failed"}
	errJobFailed = apiError{status: http.StatusBadGateway, msg: "inference failed; the GPU may be out of memory if other programs are using it, please try again"}
	errJobLost   = apiError{status: http.StatusBadGateway, msg: "inference failed: the job was lost, please try again"}
	errBusy      = apiError{status: http.StatusTooManyRequests, msg: "inference server busy"}
	errTimeout   = apiError{status: http.StatusGatewayTimeout, msg: "inference timed out"}
)

// partial is a preview of an unfinished image.
type partial struct {
	b64   []byte
	index int
}

// outcome is how a job ended: the images as base64, or an error that carries
// nothing from upstream.
type outcome struct {
	images [][]byte
	err    error
}

// running is a handler's view of its job. Nothing the handler does, or fails to
// do, can block the job.
type running struct {
	abort    context.CancelFunc // the client is gone
	accepted chan struct{}      // closed once sd-server has the job
	partials chan partial       // dropped rather than waited for
	done     chan outcome       // exactly one
}

var jobIDPattern = regexp.MustCompile(`^[A-Za-z0-9_-]{1,128}$`)

// start hands the GPU slot to a goroutine that keeps it until the job is over
// (or g.cleanup has passed trying to make it so), so that no client, gone or
// slow, can free a busy GPU or hold an idle one.
func (g *gateway) start(id string, j *job, body []byte) *running {
	ctx, cancel := context.WithTimeout(context.Background(), g.timeout*time.Duration(j.n))
	run := &running{abort: cancel, accepted: make(chan struct{}), partials: make(chan partial, 1), done: make(chan outcome, 1)}
	prompt, n, partials := j.prompt, j.n, j.partials
	g.jobs.Add(1)
	go func() {
		defer g.jobs.Done()
		defer cancel()
		jobID, err := g.submit(ctx, id, prompt, body)
		body = nil // up to tens of MB, not needed while the job runs
		if err != nil {
			<-g.slot
			run.done <- outcome{err: err}
			return
		}
		close(run.accepted)
		out, over := g.follow(ctx, id, jobID, prompt, n, partials, run.partials)
		if over {
			<-g.slot
			run.done <- out
			return
		}
		run.done <- out // answer now, then stop the job
		g.stop(id, jobID)
		<-g.slot
	}()
	return run
}

// submit posts the job and returns its id.
func (g *gateway) submit(job context.Context, id, prompt string, body []byte) (string, error) {
	// Not cancelled with the client: a job accepted unheard would keep the GPU
	// busy with nothing able to cancel it.
	deadline, _ := job.Deadline()
	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	status, data, err := g.exchange(ctx, http.MethodPost, "/sdcpp/v1/img_gen", body)
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		log.Printf("id=%s upstream error: submission timed out", id)
		return "", errTimeout
	case err != nil:
		log.Printf("id=%s upstream error: %v", id, err)
		return "", errInference
	case status != http.StatusAccepted:
		log.Printf("id=%s upstream error: status=%d body=%s", id, status, g.redact(data, prompt))
		if status == http.StatusTooManyRequests {
			return "", errBusy
		}
		return "", errInference
	}
	jobID := ""
	if json.Valid(data) {
		jobID = text(member(data, "id"))
	}
	if !jobIDPattern.MatchString(jobID) {
		log.Printf("id=%s upstream error: no usable job id", id)
		return "", errInference
	}
	return jobID, nil
}

func jobPath(jobID string) string { return "/sdcpp/v1/jobs/" + jobID }

func terminal(status string) bool {
	return status == "completed" || status == "failed" || status == "cancelled"
}

func gone(status int) bool { return status == http.StatusNotFound || status == http.StatusGone }

// follow polls a job until it ends, ctx does, or polling keeps failing. over
// reports that the GPU is known to be done with it.
func (g *gateway) follow(ctx context.Context, id, jobID, prompt string, n, partials int, previews chan<- partial) (out outcome, over bool) {
	interval := g.poll
	if partials > 0 {
		interval = g.poll * 5 / 2 // every answer carries a preview
	}
	expired := func() (outcome, bool) {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			log.Printf("id=%s job timed out", id)
		}
		return outcome{err: errTimeout}, false
	}
	failures := 0
	var seen [2]int       // pass and step of the last preview
	sent := map[int]int{} // previews per pass
	tick := time.NewTicker(interval)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return expired()
		case <-tick.C:
		}
		status, data, err := g.exchange(ctx, http.MethodGet, jobPath(jobID), nil)
		if ctx.Err() != nil {
			return expired()
		}
		if err == nil && gone(status) {
			log.Printf("id=%s upstream error: job unknown (status %d), did the server restart?", id, status)
			return outcome{err: errJobLost}, true
		}
		state := ""
		if err == nil && status == http.StatusOK && json.Valid(data) {
			state = text(member(data, "status"))
		}
		switch state {
		case "queued", "generating":
			failures = 0
			p := member(data, "preview")
			number := func(name string) int { v, _ := strconv.Atoi(string(member(p, name))); return v }
			at := [2]int{number("pass"), number("step")}
			b64 := base64Text(member(p, "b64_json"))
			// The last step would only repeat the result.
			if b64 == nil || at == seen || at[1] >= number("total_steps") || sent[at[0]] >= partials {
				continue
			}
			seen = at
			select {
			case previews <- partial{b64, sent[at[0]]}:
				sent[at[0]]++
			default: // the client is behind
			}
		case "completed":
			return g.collect(id, data, n), true
		case "failed", "cancelled":
			log.Printf("id=%s upstream error: job %s: %s", id, state, g.redact(member(data, "error"), prompt))
			return outcome{err: errJobFailed}, true
		default:
			if err == nil {
				err = fmt.Errorf("status=%d, unusable body of %d bytes", status, len(data))
			}
			log.Printf("id=%s upstream error: poll: %v", id, err)
			if failures++; failures > 2 {
				return outcome{err: errInference}, false
			}
		}
	}
}

// collect takes exactly n images out of a completed job. Nothing else is read:
// generation_info holds the prompt and internal paths.
func (g *gateway) collect(id string, data []byte, n int) outcome {
	var images [][]byte
	complete := true
	_ = each(member(member(data, "result"), "images"), func(_, v []byte) error {
		b := base64Text(member(v, "b64_json"))
		complete = complete && b != nil
		images = append(images, b)
		return nil
	})
	if len(images) != n || !complete {
		log.Printf("id=%s upstream error: %d usable images wanted, got %d entries", id, n, len(images))
		return outcome{err: errInference}
	}
	return outcome{images: images}
}

// stop cancels a job and waits for it to be over, so the slot is not given away
// while the GPU is still working.
func (g *gateway) stop(id, jobID string) {
	ctx, cancel := context.WithTimeout(context.Background(), g.cleanup)
	defer cancel()
	cancelled := false
	for {
		if !cancelled {
			status, _, err := g.exchange(ctx, http.MethodPost, jobPath(jobID)+"/cancel", nil)
			cancelled = err == nil && status < 300
		}
		status, data, err := g.exchange(ctx, http.MethodGet, jobPath(jobID), nil)
		if err == nil && (gone(status) || status == http.StatusOK && json.Valid(data) && terminal(text(member(data, "status")))) {
			return
		}
		select {
		case <-ctx.Done():
			log.Printf("id=%s job not over after %s, freeing the slot anyway", id, g.cleanup)
			return
		case <-time.After(g.poll):
		}
	}
}
