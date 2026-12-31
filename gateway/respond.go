package main

// Success responses, plain and streamed. The base64 from upstream is written
// out as it lies, never copied into another document.

import (
	"encoding/json"
	"net/http"
	"strconv"
	"time"
	"unicode/utf8"
)

type tokens struct {
	Text  int `json:"text_tokens"`
	Image int `json:"image_tokens"`
}

type usage struct {
	Input         int    `json:"input_tokens"`
	InputDetails  tokens `json:"input_tokens_details"`
	Output        int    `json:"output_tokens"`
	OutputDetails tokens `json:"output_tokens_details"`
	Total         int    `json:"total_tokens"`
}

// usage estimates what `outputs` images of this job cost: one token per 16x16
// patch, and about four characters of prompt per token.
func (j *job) usage(outputs int) usage {
	in := tokens{Text: (utf8.RuneCountInString(j.prompt) + 3) / 4, Image: j.refTokens}
	out := tokens{Image: outputs * (j.width * j.height / pixelsPerToken)}
	return usage{Input: in.Text + in.Image, InputDetails: in, Output: out.Image, OutputDetails: out,
		Total: in.Text + in.Image + out.Image}
}

// withImage is the JSON of meta, a non-empty object, with b64_json added.
func withImage(b64 []byte, meta any) [][]byte {
	m, _ := json.Marshal(meta) // cannot fail: plain structs
	return [][]byte{[]byte(`{"b64_json":"`), b64, []byte(`",`), m[1:]}
}

func respond(w http.ResponseWriter, j *job, images [][]byte) {
	meta, _ := json.Marshal(struct {
		Created    int64  `json:"created"`
		Background string `json:"background"`
		Format     string `json:"output_format"`
		Size       string `json:"size"`
		Quality    string `json:"quality"`
		Usage      usage  `json:"usage"`
	}{time.Now().Unix(), "opaque", j.format, j.size(), j.quality, j.usage(len(images))})
	parts := [][]byte{[]byte(`{"data":[`)}
	for i, b64 := range images {
		if i > 0 {
			parts = append(parts, []byte(","))
		}
		parts = append(parts, []byte(`{"b64_json":"`), b64, []byte(`"}`))
	}
	parts = append(parts, []byte("],"), meta[1:])
	length := 0
	for _, p := range parts {
		length += len(p)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(length))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	for _, p := range parts {
		if _, err := w.Write(p); err != nil {
			return
		}
	}
}

// events writes server-sent events. The first failed write sticks in err.
type events struct {
	w   http.ResponseWriter
	rc  *http.ResponseController
	err error
}

func (s *events) write(parts ...[]byte) {
	// Each write gets its own time: a stream outlives any single deadline.
	_ = s.rc.SetWriteDeadline(time.Now().Add(writeGrace))
	for _, p := range parts {
		if s.err == nil {
			_, s.err = s.w.Write(p)
		}
	}
	if s.err == nil {
		s.err = s.rc.Flush()
	}
}

func (s *events) send(name string, data ...[]byte) {
	parts := append([][]byte{[]byte("event: " + name + "\ndata: ")}, data...)
	s.write(append(parts, []byte("\n\n"))...)
}

type imageEvent struct {
	Type       string `json:"type"`
	Created    int64  `json:"created_at"`
	Size       string `json:"size"`
	Quality    string `json:"quality"`
	Background string `json:"background"`
	Format     string `json:"output_format"`
	Index      *int   `json:"partial_image_index,omitempty"`
	Usage      *usage `json:"usage,omitempty"`
}

// image sends one partial or completed event.
func (s *events) image(j *job, kind string, b64 []byte, e imageEvent) {
	name := "image_generation." + kind
	if j.edit {
		name = "image_edit." + kind
	}
	e.Type, e.Created, e.Size, e.Quality, e.Background = name, time.Now().Unix(), j.size(), j.quality, "opaque"
	s.send(name, withImage(b64, e)...)
}

func (s *events) preview(j *job, p partial) {
	s.image(j, "partial_image", p.b64, imageEvent{Format: "png", Index: &p.index}) // previews are always PNG
}

// stream answers a stream=true request. It sets w.status for the request log
// when a stream that started well does not end so.
func (g *gateway) stream(w *recorder, r *http.Request, j *job, run *running) {
	var out *outcome
	// Nothing is sent before sd-server takes the job, so earlier failures stay
	// ordinary JSON errors.
	select {
	case <-run.accepted:
	case o := <-run.done:
		out = &o
	case <-r.Context().Done():
		w.status = statusClientGone
		return
	}
	select {
	case <-run.accepted:
	default:
		failErr(w, out.err)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Accel-Buffering", "no")
	s := &events{w: w, rc: http.NewResponseController(w)}
	_ = s.rc.SetWriteDeadline(time.Now().Add(writeGrace))
	w.WriteHeader(http.StatusOK)
	s.write()

	quiet := time.NewTimer(g.heartbeat)
	defer quiet.Stop()
	for out == nil && s.err == nil {
		select {
		case p := <-run.partials:
			s.preview(j, p)
		case o := <-run.done:
			out = &o
		case <-quiet.C:
			s.write([]byte(": keep-alive\n\n"))
		case <-r.Context().Done():
			w.status = statusClientGone
			return
		}
		quiet.Reset(g.heartbeat)
	}

	switch {
	case s.err != nil:
	case out.err != nil:
		e := asAPIError(out.err)
		data, _ := json.Marshal(struct {
			Type  string      `json:"type"`
			Error errorObject `json:"error"`
		}{"error", e.object()})
		s.send("error", data)
		w.status = e.status
	default:
		// Previews were all sent before the outcome: one may still be waiting.
		select {
		case p := <-run.partials:
			s.preview(j, p)
		default:
		}
		for _, b64 := range out.images {
			u := j.usage(1)
			s.image(j, "completed", b64, imageEvent{Format: j.format, Usage: &u})
		}
	}
	if s.err != nil {
		w.status = statusClientGone
	}
}
