package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"
)

type event struct {
	name string
	data struct {
		Type       string `json:"type"`
		B64        string `json:"b64_json"`
		Created    int64  `json:"created_at"`
		Size       string `json:"size"`
		Quality    string `json:"quality"`
		Background string `json:"background"`
		Format     string `json:"output_format"`
		Index      *int   `json:"partial_image_index"`
		Usage      *usage `json:"usage"`
		Error      map[string]any
	}
}

// parseEvents checks the framing and drops comments.
func parseEvents(t *testing.T, body string) (out []event) {
	t.Helper()
	if body != "" && !strings.HasSuffix(body, "\n\n") || strings.Contains(body, "[DONE]") {
		t.Errorf("framing: %q", body)
	}
	for _, frame := range strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		if strings.HasPrefix(frame, ":") {
			continue
		}
		name, data, ok := strings.Cut(frame, "\ndata: ")
		var e event
		e.name, ok = strings.CutPrefix(name, "event: ")
		if err := json.Unmarshal([]byte(data), &e.data); !ok || err != nil || e.data.Type != e.name {
			t.Errorf("frame %q: %v", frame, err)
		}
		out = append(out, e)
	}
	return out
}

func names(events []event) string {
	var s []string
	for _, e := range events {
		s = append(s, e.name)
	}
	return strings.Join(s, " ")
}

// previews answers each poll with the next (pass, step), then lets the job end.
func previews(at ...[2]int) func(http.ResponseWriter, int) bool {
	return func(w http.ResponseWriter, poll int) bool {
		if poll > len(at) {
			return false
		}
		p := at[poll-1]
		fmt.Fprintf(w, `{"status":"generating","preview":{"pass":%d,"step":%d,"total_steps":16,"b64_json":"%s"}}`, p[0], p[1], image64(10*p[0]+p[1]))
		return true
	}
}

// unhurried leaves the handler time to take each preview before the next.
func unhurried(g *gateway, _ *http.Server) { g.poll = 10 * time.Millisecond }

func TestStreamEvents(t *testing.T) {
	sd := newSD(t)
	// Repeats, more previews than asked for, the final step, and a second pass.
	sd.onPoll = previews([2]int{1, 4}, [2]int{1, 4}, [2]int{1, 8}, [2]int{1, 12}, [2]int{1, 14}, [2]int{1, 16},
		[2]int{2, 4}, [2]int{2, 4}, [2]int{2, 16})
	e := start(t, sd, unhurried)
	r := e.gen(`{"prompt":"olá, gato","stream":true,"partial_images":3,"n":2,"size":"512x512","output_format":"jpeg","quality":"high"}`)
	expect(t, "stream", r, 200)
	for k, v := range map[string]string{"Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no"} {
		if r.hdr.Get(k) != v {
			t.Errorf("%s: %q", k, r.hdr.Get(k))
		}
	}
	if f, _ := sd.last(); f["preview"] != "vae" || f["preview_interval"] != "4" {
		t.Errorf("upstream preview %q every %q", f["preview"], f["preview_interval"])
	}
	events := parseEvents(t, r.body)
	const p, c = "image_generation.partial_image", "image_generation.completed"
	if got, want := names(events), strings.Join([]string{p, p, p, p, c, c}, " "); got != want {
		t.Fatalf("events: %s", got)
	}
	for i, want := range []struct {
		index, image int
	}{{0, 14}, {1, 18}, {2, 22}, {0, 24}} {
		d := events[i].data
		if d.Index == nil || *d.Index != want.index || d.B64 != image64(want.image) || d.Format != "png" || d.Usage != nil {
			t.Errorf("partial %d: %+v", i, d)
		}
	}
	for i, ev := range events {
		if d := ev.data; d.Size != "512x512" || d.Quality != "high" || d.Background != "opaque" || time.Since(time.Unix(d.Created, 0)) > time.Minute {
			t.Errorf("event %d: %+v", i, d)
		}
	}
	for i := range 2 {
		d := events[4+i].data
		want := usage{Input: 3, InputDetails: tokens{Text: 3}, Output: 1024, OutputDetails: tokens{Image: 1024}, Total: 1027}
		if d.B64 != image64(i) || d.Format != "jpeg" || d.Index != nil || d.Usage == nil || *d.Usage != want {
			t.Errorf("completed %d: %+v", i, d)
		}
	}
	if strings.Contains(r.body, "gguf") || strings.Contains(r.body, "generation_info") || strings.Contains(r.body, "gato") {
		t.Error("upstream detail leaked")
	}
	if len(e.g.slot) != 0 {
		t.Error("slot not freed")
	}
}

func TestStreamPartialCounts(t *testing.T) {
	for partials, interval := range map[int]string{0: "", 1: "8", 2: "5", 3: "4"} {
		sd := newSD(t)
		sd.onPoll = previews([2]int{1, 4}, [2]int{1, 8}, [2]int{1, 12}, [2]int{1, 15})
		e := start(t, sd, unhurried)
		r := e.gen(fmt.Sprintf(`{"prompt":"a","stream":true,"partial_images":%d}`, partials))
		if got := strings.Count(r.body, "event: image_generation.partial_image"); got != partials {
			t.Errorf("partial_images=%d: got %d", partials, got)
		}
		if f, _ := sd.last(); f["preview_interval"] != interval || (partials == 0) != (f["preview"] == "") {
			t.Errorf("partial_images=%d: preview %q interval %q", partials, f["preview"], f["preview_interval"])
		}
	}
}

func TestStreamEdit(t *testing.T) {
	sd := newSD(t)
	sd.onPoll = previews([2]int{1, 8})
	e := start(t, sd, unhurried)
	for _, r := range []reply{
		e.edit([]string{"stream", "true", "partial_images", "1"}, blank(512, 512)),
		e.editJSON(`{"prompt":"x","stream":true,"images":[{"image_url":"` + dataOf(blank(512, 512)) + `"}]}`),
	} {
		events := parseEvents(t, r.body)
		if last := events[len(events)-1]; last.name != "image_edit.completed" || last.data.Usage.InputDetails.Image != 1024 {
			t.Errorf("events: %s", r.body)
		}
		for _, ev := range events[:len(events)-1] {
			if ev.name != "image_edit.partial_image" {
				t.Errorf("event %s", ev.name)
			}
		}
		sd.mu.Lock()
		for _, j := range sd.jobs {
			j.polls = 0
		}
		sd.mu.Unlock()
	}
}

// Until sd-server has the job, failures are ordinary JSON errors.
func TestStreamErrorBeforeAccept(t *testing.T) {
	sd := newSD(t)
	sd.onSubmit = func(w http.ResponseWriter, _ *http.Request) bool { w.WriteHeader(429); return true }
	e := start(t, sd)
	for body, want := range map[string]int{`{"prompt":"a","stream":true}`: 429, `{"prompt":"","stream":true}`: 400} {
		r := e.gen(body)
		expect(t, body, r, want)
		if r.hdr.Get("Content-Type") != "application/json" || apiErr(t, r) == nil {
			t.Errorf("%s: %v %s", body, r.hdr, r.body)
		}
	}
}

func TestStreamErrorMidway(t *testing.T) {
	for _, c := range []struct {
		name   string
		status int
		poll   func(http.ResponseWriter, int) bool
	}{
		{"failed", 502, func(w http.ResponseWriter, _ int) bool {
			io.WriteString(w, `{"status":"failed","error":{"message":"CUDA /models/x.gguf"}}`)
			return true
		}},
		{"lost", 502, func(w http.ResponseWriter, _ int) bool { w.WriteHeader(404); return true }},
		{"timeout", 504, nil},
	} {
		sd := newSD(t)
		sd.hold, sd.onPoll = make(chan struct{}), c.poll
		e := start(t, sd, timeout(200*time.Millisecond))
		logs := capture(t)
		r := e.gen(`{"prompt":"a","stream":true}`)
		expect(t, c.name, r, 200)
		events := parseEvents(t, r.body)
		if len(events) != 1 || events[0].name != "error" {
			t.Fatalf("%s: %s", c.name, r.body)
		}
		got := events[0].data.Error
		if len(got) != 4 || got["type"] != "server_error" || got["message"] == "" || strings.Contains(r.body, "CUDA") {
			t.Errorf("%s: %s", c.name, r.body)
		}
		eventually(t, "log", func() bool { return strings.Contains(logs.String(), fmt.Sprintf("status=%d", c.status)) })
		eventually(t, "slot to free", func() bool { return len(e.g.slot) == 0 })
	}
}

// open starts a streaming request and leaves the reading to the caller.
func (e env) open(t *testing.T, ctx context.Context, body string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(ctx, "POST", e.url+"/v1/images/generations", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+testKey)
	req.Header.Set("Content-Type", "application/json")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { res.Body.Close() })
	return res
}

func readLine(t *testing.T, r *bufio.Reader, want string) {
	t.Helper()
	if line, err := r.ReadString('\n'); line != want {
		t.Fatalf("read %.80q %v, want %q", line, err, want)
	}
}

func TestStreamDisconnectCancels(t *testing.T) {
	sd := newSD(t)
	sd.hold, sd.stubborn = make(chan struct{}), true
	e := start(t, sd, unhurried)
	logs := capture(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	res := e.open(t, ctx, `{"prompt":"a","stream":true}`)
	if res.StatusCode != 200 { // headers arrive while the job is still running
		t.Fatal(res.Status)
	}
	cancel()
	wait(t, "cancel", sd.cancelled)
	eventually(t, "log", func() bool { return strings.Contains(logs.String(), "status=499") })
	expect(t, "while the abandoned job runs", e.gen(cat), 429)
	close(sd.hold)
	eventually(t, "slot to free", func() bool { return len(e.g.slot) == 0 })
}

func TestStreamKeepAlive(t *testing.T) {
	sd := newSD(t)
	sd.hold = make(chan struct{})
	e := start(t, sd, func(g *gateway, s *http.Server) {
		g.heartbeat = 20 * time.Millisecond
		s.WriteTimeout = 50 * time.Millisecond // each write extends the deadline
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	res := e.open(t, ctx, `{"prompt":"a","stream":true}`)
	r := bufio.NewReader(res.Body)
	for range 6 {
		readLine(t, r, ": keep-alive\n")
		readLine(t, r, "\n")
	}
	close(sd.hold)
	rest, err := io.ReadAll(r)
	if err != nil || !bytes.Contains(rest, []byte("event: image_generation.completed\n")) {
		t.Errorf("end of stream: %.200s %v", rest, err)
	}
}

func TestStreamSlowClientDoesNotHoldTheSlot(t *testing.T) {
	sd := newSD(t)
	big := strings.Repeat("A", 4<<20)
	sd.onPoll = func(w http.ResponseWriter, poll int) bool {
		if poll > 6 || !strings.HasSuffix(fmt.Sprint(sd.req["preview"]), "vae") {
			return false
		}
		fmt.Fprintf(w, `{"status":"generating","preview":{"pass":%d,"step":8,"total_steps":16,"b64_json":"%s"}}`, poll, big)
		return true
	}
	e := start(t, sd)
	c := send(t, e.addr, `{"prompt":"a","stream":true,"partial_images":3,"n":10}`)
	c.(*net.TCPConn).SetReadBuffer(4096)
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := io.ReadFull(c, make([]byte, 12)); err != nil {
		t.Fatal(err)
	}
	// The client reads nothing more: the job still finishes and frees the GPU.
	eventually(t, "slot to free", func() bool { return len(e.g.slot) == 0 })
	expect(t, "while first client does not read", e.gen(cat), 200)
}
