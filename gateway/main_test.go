package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"io"
	"log"
	"math"
	"math/rand"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testKey = "abcdefghijklmnopqrstuvwxyz0123456789"

func TestMain(m *testing.M) {
	log.SetOutput(io.Discard)
	os.Exit(m.Run())
}

// ---------- helpers ----------

// sdServer is a fake upstream. It records requests and, when hold is set, keeps
// each job running until released, ignoring disconnects like the real one.
type sdServer struct {
	t         *testing.T
	hold      chan struct{}
	started   chan struct{}
	cancelled chan struct{}
	active    atomic.Int32
	maxActive atomic.Int32

	mu     sync.Mutex
	fields map[string]string
	files  [][]byte
}

func newSD(t *testing.T) *sdServer {
	return &sdServer{t: t, started: make(chan struct{}, 32), cancelled: make(chan struct{}, 32)}
}

func (s *sdServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("Authorization") != "Bearer "+testKey {
		s.t.Error("wrong forwarded auth")
	}
	if r.Host != "localhost" {
		s.t.Errorf("sd-server rejects Host %q", r.Host)
	}
	if r.Method == "GET" {
		io.WriteString(w, `{"data":[]}`)
		return
	}
	fields, files := map[string]string{}, [][]byte{}
	if mr, err := r.MultipartReader(); err == nil {
		for {
			p, err := mr.NextPart()
			if err != nil {
				break
			}
			b, _ := io.ReadAll(p)
			if p.FileName() != "" {
				files = append(files, b)
			} else {
				fields[p.FormName()] = string(b)
			}
		}
	} else {
		var m map[string]any
		json.NewDecoder(r.Body).Decode(&m)
		for k, v := range m {
			fields[k] = fmt.Sprint(v)
		}
	}
	s.mu.Lock()
	s.fields, s.files = fields, files
	s.mu.Unlock()
	n := s.active.Add(1)
	defer s.active.Add(-1)
	if n > s.maxActive.Load() {
		s.maxActive.Store(n)
	}
	s.started <- struct{}{}
	if s.hold != nil {
		select {
		case <-s.hold:
		case <-r.Context().Done():
			s.cancelled <- struct{}{}
			return
		}
	}
	io.WriteString(w, `{"data":[]}`)
}

func (s *sdServer) last() (map[string]string, [][]byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.fields, s.files
}

type env struct {
	g    *gateway
	url  string
	addr string
}

// start runs the gateway behind a real server configured as main() does.
func start(t *testing.T, up http.Handler, tune ...func(*gateway, *http.Server)) env {
	u := httptest.NewServer(up)
	g := newGateway(testKey, u.URL, 1048576, 1, 20*time.Second)
	s := httptest.NewUnstartedServer(g)
	s.Config = g.server()
	for _, f := range tune {
		f(g, s.Config)
	}
	s.Start()
	t.Cleanup(func() {
		s.CloseClientConnections()
		s.Close()
		u.CloseClientConnections()
		u.Close()
	})
	return env{g, s.URL, s.Listener.Addr().String()}
}

func timeout(d time.Duration) func(*gateway, *http.Server) {
	return func(g *gateway, _ *http.Server) { g.timeout = d }
}

type reply struct {
	code int
	body string
	hdr  http.Header
}

func (e env) do(method, path, ct string, body []byte, headers ...string) reply {
	r, _ := http.NewRequest(method, e.url+path, bytes.NewReader(body))
	r.Header.Set("Authorization", "Bearer "+testKey)
	if ct != "" {
		r.Header.Set("Content-Type", ct)
	}
	for i := 0; i+1 < len(headers); i += 2 {
		r.Header.Set(headers[i], headers[i+1])
	}
	res, err := (&http.Client{Timeout: 10 * time.Second}).Do(r)
	if err != nil {
		return reply{body: err.Error()}
	}
	defer res.Body.Close()
	b, _ := io.ReadAll(res.Body)
	return reply{res.StatusCode, string(b), res.Header}
}

const cat = `{"prompt":"a cat"}`

func (e env) gen(body string) reply {
	return e.do("POST", "/v1/images/generations", "application/json", []byte(body))
}

func form(fields []string, files ...[]byte) ([]byte, string) {
	var b bytes.Buffer
	m := multipart.NewWriter(&b)
	for i := 0; i+1 < len(fields); i += 2 {
		m.WriteField(fields[i], fields[i+1])
	}
	for _, f := range files {
		w, _ := m.CreateFormFile("image", "a.bin")
		w.Write(f)
	}
	m.Close()
	return b.Bytes(), m.FormDataContentType()
}

func (e env) edit(fields []string, files ...[]byte) reply {
	b, ct := form(append([]string{"prompt", "x"}, fields...), files...)
	return e.do("POST", "/v1/images/edits", ct, b)
}

func expect(t *testing.T, what string, r reply, code int) {
	t.Helper()
	if r.code != code {
		t.Errorf("%s: got %d %.200s, want %d", what, r.code, r.body, code)
	}
}

func eventually(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !ok(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

func pngBytes(img image.Image) []byte {
	var b bytes.Buffer
	png.Encode(&b, img)
	return b.Bytes()
}

func jpegBytes(img image.Image) []byte {
	var b bytes.Buffer
	jpeg.Encode(&b, img, &jpeg.Options{Quality: 90})
	return b.Bytes()
}

func blank(w, h int) []byte { return pngBytes(image.NewGray(image.Rect(0, 0, w, h))) }

func dims(t *testing.T, data []byte) string {
	t.Helper()
	c, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("forwarded image: %v", err)
	}
	return fmt.Sprintf("%dx%d", c.Width, c.Height)
}

func chunk(typ string, data []byte) []byte {
	b := binary.BigEndian.AppendUint32(nil, uint32(len(data)))
	b = append(append(b, typ...), data...)
	return binary.BigEndian.AppendUint32(b, crc32.ChecksumIEEE(b[4:]))
}

// padded grows a PNG to n bytes with an ancillary chunk.
func padded(p []byte, n int) []byte {
	end := len(p) - 12
	out := append(append([]byte{}, p[:end]...), chunk("teXt", make([]byte, n-len(p)-12))...)
	return append(out, p[end:]...)
}

func header(w, h uint32) []byte {
	ihdr := binary.BigEndian.AppendUint32(binary.BigEndian.AppendUint32(nil, w), h)
	return append([]byte("\x89PNG\r\n\x1a\n"), chunk("IHDR", append(ihdr, 8, 2, 0, 0, 0))...)
}

func withExif(j []byte, orientation byte, little bool) []byte {
	tiff := []byte{'M', 'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0}
	if little {
		tiff = []byte{'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0, 0, 0, 0, 0}
	}
	p := append([]byte("Exif\x00\x00"), tiff...)
	out := append([]byte{}, j[:2]...)
	out = append(out, 0xff, 0xe1, byte((len(p)+2)>>8), byte(len(p)+2))
	return append(append(out, p...), j[2:]...)
}

// ---------- routing, auth, fields ----------

func TestGateway(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for _, c := range []struct {
		method, path, body, key string
		want                    int
	}{
		{"GET", "/healthz", "", "", 200},
		{"GET", "/v1/models", "", testKey, 200},
		{"GET", "/v1/models", "", "bad", 401},
		{"GET", "/v1/models?x=1", "", testKey, 400},
		{"DELETE", "/v1/models", "", testKey, 405},
		{"POST", "/sdcpp/v1/img_gen", "{}", testKey, 404},
		{"POST", "/v1/images/generations", cat, testKey, 200},
		{"POST", "/v1/images/generations", `{"prompt":"a cat","n":2}`, testKey, 400},
		{"POST", "/v1/images/generations", `{"prompt":"a cat","size":"2048x2048"}`, testKey, 400},
		{"POST", "/v1/images/generations", `{"prompt":"<sd_cpp_extra_args>"}`, testKey, 400},
		{"POST", "/v1/images/generations", `{"prompt":"a cat","foo":true}`, testKey, 400},
	} {
		r := e.do(c.method, c.path, "application/json", []byte(c.body), "Authorization", "Bearer "+c.key)
		expect(t, c.method+" "+c.path+" "+c.body, r, c.want)
	}
	f, _ := sd.last()
	if f["n"] != "1" || f["size"] != "1024x1024" || f["output_format"] != "png" || f["prompt"] != "a cat" {
		t.Errorf("wrong defaults: %v", f)
	}
	expect(t, "edit", e.edit(nil, blank(256, 256)), 200)
	e.g.slot <- struct{}{}
	r := e.gen(cat)
	expect(t, "busy", r, 429)
	if r.hdr.Get("Retry-After") == "" || !strings.Contains(r.body, "rate_limit_error") {
		t.Errorf("busy reply: %v %s", r.hdr, r.body)
	}
	expect(t, "healthz while busy", e.do("GET", "/healthz", "", nil), 200)
}

func TestAuth(t *testing.T) {
	e := start(t, newSD(t))
	for header, want := range map[string]int{
		"Bearer " + testKey: 200, "bearer " + testKey: 200, "BEARER " + testKey: 200,
		"Bearer wrong": 401, "Basic " + testKey: 401, testKey: 401, "": 401,
	} {
		expect(t, header, e.do("GET", "/v1/models", "", nil, "Authorization", header), want)
	}
	expect(t, "x-api-key", e.do("GET", "/v1/models", "", nil, "Authorization", "", "X-Api-Key", testKey), 200)
}

func TestFields(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for _, extra := range []string{`"quality":"auto"`, `"style":"vivid"`, `"user":"u1"`, `"background":null`, `"moderation":{"a":1}`,
		`"stream":false`, `"n":1`, `"size":"auto"`, `"response_format":"b64_json"`, `"model":"flux3-klein"`} {
		expect(t, extra, e.gen(`{"prompt":"a",`+extra+`}`), 200)
	}
	for extra, named := range map[string]string{
		`"output_compression":90`: "output_compression", `"Prompt":"b"`: "Prompt", `"stream":true`: "stream",
		`"n":0`: "n must", `"n":"1"`: "n must", `"size":"+512x+512"`: "size", `"size":"-512x512"`: "size",
		`"size":"512X512"`: "size", `"size":"99999999999999999999x16"`: "size", `"prompt":7`: "prompt",
	} {
		r := e.gen(`{"prompt":"a",` + extra + `}`)
		expect(t, extra, r, 400)
		if !strings.Contains(r.body, named) {
			t.Errorf("%s: error does not name the field: %s", extra, r.body)
		}
	}
	for _, body := range []string{`{"prompt":"a"}{}`, `{"prompt":"a"}x`, `[]`, `null`, ``, "{\"prompt\":\"a\xff\"}"} {
		expect(t, body, e.gen(body), 400)
	}
	expect(t, "canonical size", e.gen(`{"prompt":"a","size":"0512x0512"}`), 200)
	if f, _ := sd.last(); f["size"] != "512x512" {
		t.Errorf("size forwarded as %q", f["size"])
	}
	for _, field := range []string{"quality", "style", "user", "background", "moderation", "seed"} {
		expect(t, "edit "+field, e.edit([]string{field, "1"}, blank(256, 256)), 200)
	}
	expect(t, "edit stream=false", e.edit([]string{"stream", "false"}, blank(256, 256)), 200)
	for _, f := range [][]string{{"mask", "a"}, {"stream", "true"}, {"n", "0"}, {"prompt", "again"}, {"input_fidelity", "high"}} {
		r := e.edit(f, blank(256, 256))
		expect(t, "edit "+f[0], r, 400)
		if !strings.Contains(r.body, f[0]) {
			t.Errorf("error does not name %s: %s", f[0], r.body)
		}
	}
	b, ct := form([]string{"prompt", "cat \xff\xfe"}, blank(256, 256))
	expect(t, "edit invalid utf-8", e.do("POST", "/v1/images/edits", ct, b), 400)
}

func TestSeedAndPromptMarkup(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for _, seed := range []string{"0", "42", "9007199254740991"} {
		want := `a <cat><sd_cpp_extra_args>{"seed":` + seed + `}</sd_cpp_extra_args>`
		expect(t, "gen seed", e.gen(`{"prompt":"a <cat>","seed":`+seed+`}`), 200)
		if f, _ := sd.last(); f["prompt"] != want {
			t.Errorf("gen prompt %q", f["prompt"])
		}
		expect(t, "edit seed", e.edit([]string{"seed", seed}, blank(256, 256)), 200)
		if f, _ := sd.last(); f["prompt"] != `x<sd_cpp_extra_args>{"seed":`+seed+`}</sd_cpp_extra_args>` {
			t.Errorf("edit prompt %q", f["prompt"])
		}
	}
	for _, seed := range []string{"9007199254740992", "-1", "1.5", "1e3", `"1"`, "true", "[1]"} {
		expect(t, "seed "+seed, e.gen(`{"prompt":"a","seed":`+seed+`}`), 400)
	}
	for _, p := range []string{`<sd_cpp_extra_args>{}`, `<SD_CPP_EXTRA_ARGS>`, `\u003csd_cpp\u005fextra_args\u003e`,
		`<image:1>`, `\u003cIMAGE:1>`, `<lora:x:1>`, `<LoRA:x:1>`} {
		expect(t, p, e.gen(`{"prompt":"`+p+`","seed":1}`), 400)
	}
	expect(t, "16000 bytes", e.gen(`{"prompt":"`+strings.Repeat("a", 16000)+`","seed":1}`), 200)
	expect(t, "16001 bytes", e.gen(`{"prompt":"`+strings.Repeat("a", 16001)+`"}`), 400)
}

// ---------- images ----------

func TestFit(t *testing.T) {
	for _, c := range []struct{ w, h, pixels int }{
		{4032, 3024, 1 << 20}, {1080, 1350, 1 << 20}, {1920, 1080, 1 << 20}, {1023, 767, 1 << 20}, {800, 600, 1 << 20},
		{64, 64, 1 << 20}, {100, 64, 1 << 20}, {64, 1024, 1 << 20}, {4096, 256, 1 << 20}, {5000, 3000, 16 << 20},
		{4096, 4096, 16 << 20}, {3000, 4000, 262144},
	} {
		w, h, ok := fit(c.w, c.h, c.pixels)
		aspect := math.Abs(math.Log(float64(w) / float64(h) * float64(c.h) / float64(c.w)))
		if !ok || w%16 != 0 || h%16 != 0 || min(w, h) < 256 || max(w, h) > 4096 || w*h > c.pixels || aspect > 0.04 {
			t.Errorf("fit(%v) = %dx%d %v (aspect error %.3f)", c, w, h, ok, aspect)
		}
	}
	for _, c := range [][2]int{{1024, 1024}, {640, 480}, {1280, 720}, {512, 768}, {4096, 256}} {
		if w, h, _ := fit(c[0], c[1], 1<<20); w != c[0] || h != c[1] {
			t.Errorf("conforming %v changed to %dx%d", c, w, h)
		}
	}
	for _, c := range [][3]int{{4000, 100, 1 << 20}, {64, 2000, 1 << 20}, {400, 300, 65536}} {
		if w, h, ok := fit(c[0], c[1], c[2]); ok {
			t.Errorf("fit(%v) accepted as %dx%d", c, w, h)
		}
	}
}

func TestOrdinaryPhotos(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for _, s := range [][2]int{{4032, 3024}, {1023, 767}, {1080, 1350}, {800, 600}, {100, 80}} {
		expect(t, fmt.Sprint(s), e.edit(nil, jpegBytes(image.NewGray(image.Rect(0, 0, s[0], s[1])))), 200)
		w, h, _ := fit(s[0], s[1], 1<<20)
		f, files := sd.last()
		want := fmt.Sprintf("%dx%d", w, h)
		if got := dims(t, files[0]); got != want || f["size"] != want {
			t.Errorf("%v forwarded as %s size %s, want %s", s, got, f["size"], want)
		}
	}
}

func TestPassthroughAndSizes(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for name, in := range map[string][]byte{
		"png":          blank(512, 768),
		"jpeg":         jpegBytes(image.NewRGBA(image.Rect(0, 0, 512, 768))),
		"jpeg orient1": withExif(jpegBytes(image.NewRGBA(image.Rect(0, 0, 512, 768))), 1, false),
		"16-bit png":   pngBytes(image.NewNRGBA64(image.Rect(0, 0, 512, 768))),
	} {
		for _, size := range []string{"", "auto"} {
			expect(t, name, e.edit([]string{"size", size}, in), 200)
			f, files := sd.last()
			if !bytes.Equal(files[0], in) || f["size"] != "512x768" {
				t.Errorf("%s: not forwarded byte for byte (size %s)", name, f["size"])
			}
		}
	}
	expect(t, "explicit size", e.edit([]string{"size", "1024x1024"}, blank(512, 768)), 200)
	if f, _ := sd.last(); f["size"] != "1024x1024" {
		t.Errorf("explicit size forwarded as %s", f["size"])
	}
	expect(t, "16-bit resize", e.edit(nil, pngBytes(image.NewNRGBA64(image.Rect(0, 0, 1023, 767)))), 200)
	if _, files := sd.last(); dims(t, files[0]) != "1024x768" {
		t.Errorf("16-bit forwarded as %s", dims(t, files[0]))
	}
}

func TestEXIFOrientation(t *testing.T) {
	// Quadrants of the stored image, clockwise from top left.
	colors := []color.RGBA{{220, 0, 0, 255}, {0, 220, 0, 255}, {0, 0, 220, 255}, {220, 220, 220, 255}}
	const w, h = 512, 256
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	for i, r := range []image.Rectangle{image.Rect(0, 0, w/2, h/2), image.Rect(w/2, 0, w, h/2), image.Rect(w/2, h/2, w, h), image.Rect(0, h/2, w/2, h)} {
		draw.Draw(src, r, image.NewUniform(colors[i]), image.Point{}, draw.Src)
	}
	// Which stored quadrant shows at each displayed corner, clockwise from top left.
	want := map[byte][4]int{
		1: {0, 1, 2, 3}, 2: {1, 0, 3, 2}, 3: {2, 3, 0, 1}, 4: {3, 2, 1, 0},
		5: {0, 3, 2, 1}, 6: {3, 0, 1, 2}, 7: {2, 1, 0, 3}, 8: {1, 2, 3, 0},
	}
	sd := newSD(t)
	e := start(t, sd)
	for o := byte(1); o <= 8; o++ {
		in := withExif(jpegBytes(src), o, o%2 == 0)
		if got := exifOrientation(in); got != int(o) {
			t.Fatalf("parsed orientation %d, want %d", got, o)
		}
		expect(t, "exif", e.edit(nil, in), 200)
		f, files := sd.last()
		size := "512x256"
		if o >= 5 {
			size = "256x512"
		}
		if dims(t, files[0]) != size || f["size"] != size {
			t.Fatalf("orientation %d: %s size %s, want %s", o, dims(t, files[0]), f["size"], size)
		}
		if o > 1 && bytes.Contains(files[0], []byte("Exif")) {
			t.Errorf("orientation %d: EXIF still present", o)
		}
		img, _, _ := image.Decode(bytes.NewReader(files[0]))
		dw, dh := img.Bounds().Dx(), img.Bounds().Dy()
		for corner, p := range []image.Point{{20, 20}, {dw - 20, 20}, {dw - 20, dh - 20}, {20, dh - 20}} {
			r, g, b, _ := img.At(p.X, p.Y).RGBA()
			c := colors[want[o][corner]]
			near := func(v uint32, x uint8) bool { return math.Abs(float64(v>>8)-float64(x)) < 25 }
			if !near(r, c.R) || !near(g, c.G) || !near(b, c.B) {
				t.Errorf("orientation %d corner %d: got %d,%d,%d want %v", o, corner, r>>8, g>>8, b>>8, c)
			}
		}
	}
}

func TestEXIFMalformed(t *testing.T) {
	good := withExif(jpegBytes(image.NewGray(image.Rect(0, 0, 64, 64))), 6, false)[:48]
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 50000; i++ {
		b := append([]byte{}, good[:rng.Intn(len(good)+1)]...)
		for n := rng.Intn(4) + 1; n > 0 && len(b) > 0; n-- {
			b[rng.Intn(len(b))] = byte(rng.Intn(256))
		}
		if o := exifOrientation(b); o < 1 || o > 8 {
			t.Fatalf("orientation %d from %x", o, b)
		}
	}
}

func TestResize(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	src.Set(0, 0, color.NRGBA{255, 0, 0, 0}) // invisible red must not bleed
	src.Set(1, 0, color.NRGBA{0, 0, 255, 255})
	got := color.NRGBAModel.Convert(resize(src, 1, 1).At(0, 0)).(color.NRGBA)
	if got.R != 0 || got.B < 253 || got.A < 127 || got.A > 129 {
		t.Errorf("alpha average: %+v", got)
	}
	ramp := image.NewGray(image.Rect(0, 0, 4, 1))
	copy(ramp.Pix, []byte{0, 100, 200, 100})
	for _, c := range []struct {
		w    int
		want []uint8
	}{
		{2, []uint8{50, 150}},                            // area average
		{8, []uint8{0, 25, 75, 125, 175, 175, 125, 100}}, // bilinear
		{4, []uint8{0, 100, 200, 100}},                   // identity
	} {
		out := resize(ramp, c.w, 1)
		for x, v := range c.want {
			if out.Pix[x*4] != v || out.Pix[x*4+3] != 255 {
				t.Errorf("width %d pixel %d = %d, want %d", c.w, x, out.Pix[x*4], v)
			}
		}
	}
}

func TestLimits(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd, func(g *gateway, _ *http.Server) { g.refs = 3 })
	small := blank(512, 512)
	nine := padded(small, 9<<20)
	expect(t, "12 MiB", e.edit(nil, padded(small, maxImage)), 200)
	expect(t, "image over 12 MiB", e.edit(nil, padded(small, maxImage+1)), 413)
	expect(t, "body over 24 MiB", e.edit(nil, nine, nine, nine), 413)
	b, ct := form([]string{"prompt", "x"}, small)
	expect(t, "epilogue", e.do("POST", "/v1/images/edits", ct, append(b, make([]byte, maxBody)...)), 413)
	expect(t, "JSON over 128 KiB", e.gen(`{"prompt":"a","user":"`+strings.Repeat("u", maxJSON)+`"}`), 413)
	expect(t, "over 16 MP", e.edit(nil, header(4097, 4096)), 413)
	expect(t, "huge header", e.edit(nil, header(100000, 100000)), 413)
	expect(t, "side under 64", e.edit(nil, blank(63, 512)), 400)
	r := e.edit(nil, blank(2000, 64))
	expect(t, "extreme aspect", r, 400)
	if !strings.Contains(r.body, "aspect ratio") {
		t.Errorf("unclear: %s", r.body)
	}
	expect(t, "not an image", e.edit(nil, []byte("RIFF\x00\x00\x00\x00WEBPVP8 ")), 400)
	expect(t, "truncated", e.edit(nil, small[:len(small)/2]), 400)
	expect(t, "no image", e.edit(nil), 400)
	expect(t, "four images", e.edit(nil, small, small, small, small), 400)
	// Errors found while holding the slot must give it back.
	expect(t, "after errors", e.gen(cat), 200)
	if len(e.g.slot) != 0 || len(e.g.uploads) != 0 {
		t.Errorf("leaked: slot %d uploads %d", len(e.g.slot), len(e.g.uploads))
	}
}

func TestTrailingJSONBombDoesNotAllocate(t *testing.T) {
	g := newGateway(testKey, "http://unused.invalid", 1<<20, 1, time.Second)
	for _, c := range []struct{ size, want int }{{8 << 20, 413}, {maxJSON - 100, 400}} {
		body := []byte(cat + "[" + strings.Repeat("{},", (c.size-len(cat))/3) + "{}]")
		r := httptest.NewRequest("POST", "/v1/images/generations", bytes.NewReader(body))
		r.Header.Set("Authorization", "Bearer "+testKey)
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		g.ServeHTTP(w, r)
		runtime.ReadMemStats(&after)
		if w.Code != c.want {
			t.Errorf("%d bytes: status %d, want %d", c.size, w.Code, c.want)
		}
		if n := after.TotalAlloc - before.TotalAlloc; n > 1<<20 {
			t.Errorf("%d bytes: %d bytes allocated", c.size, n)
		}
	}
}

// ---------- the slot ----------

// stall sends headers promising 1000 bytes, then only part of them.
func stall(t *testing.T, addr, sent string) net.Conn {
	c, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	fmt.Fprintf(c, "POST /v1/images/generations HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n%s", testKey, sent)
	return c
}

func TestStalledBodiesDoNotHoldTheSlot(t *testing.T) {
	e := start(t, newSD(t), func(_ *gateway, s *http.Server) { s.ReadTimeout = 700 * time.Millisecond })
	for _, sent := range []string{"", `{"prompt":"a","size":"1x1"}`, `{"seed":1,`} {
		stall(t, e.addr, sent)
	}
	eventually(t, "stalls to be read", func() bool { return len(e.g.uploads) == 3 })
	expect(t, "while others stall", e.gen(cat), 200)
	for range maxUploads - 3 {
		stall(t, e.addr, "")
	}
	eventually(t, "uploads full", func() bool { return len(e.g.uploads) == maxUploads })
	r := e.gen(cat)
	expect(t, "ninth upload", r, 429)
	if r.hdr.Get("Retry-After") == "" {
		t.Error("no Retry-After")
	}
	eventually(t, "read timeout to free uploads", func() bool { return len(e.g.uploads) == 0 })
	expect(t, "after read timeout", e.gen(cat), 200)
}

func TestSlowReaderDoesNotHoldTheSlot(t *testing.T) {
	big := []byte(`{"data":"` + strings.Repeat("A", 8<<20) + `"}`)
	e := start(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Write(big)
	}))
	c, err := net.Dial("tcp", e.addr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	c.(*net.TCPConn).SetReadBuffer(4096)
	fmt.Fprintf(c, "POST /v1/images/generations HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", testKey, len(cat), cat)
	// Read the start of the response, then nothing more.
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := io.ReadFull(c, make([]byte, 12)); err != nil {
		t.Fatal(err)
	}
	expect(t, "while first client does not read", e.gen(cat), 200)
}

func TestDisconnectKeepsTheSlot(t *testing.T) {
	sd := newSD(t)
	sd.hold = make(chan struct{})
	e := start(t, sd)
	var logs syncBuffer
	log.SetOutput(&logs)
	defer log.SetOutput(io.Discard)
	ctx, cancel := context.WithCancel(context.Background())
	b, ct := form([]string{"prompt", "x"}, blank(256, 256))
	req, _ := http.NewRequestWithContext(ctx, "POST", e.url+"/v1/images/edits", bytes.NewReader(b))
	req.Header.Set("Authorization", "Bearer "+testKey)
	req.Header.Set("Content-Type", ct)
	go http.DefaultClient.Do(req)
	<-sd.started
	cancel()
	eventually(t, "handler to notice the disconnect", func() bool { return strings.Contains(logs.String(), "status=499") })
	for range 3 {
		expect(t, "while the abandoned job runs", e.gen(cat), 429)
	}
	expect(t, "healthz during job", e.do("GET", "/healthz", "", nil), 200)
	close(sd.hold)
	eventually(t, "slot to free", func() bool { return len(e.g.slot) == 0 })
	expect(t, "afterwards", e.gen(cat), 200)
	if sd.maxActive.Load() != 1 {
		t.Errorf("%d jobs ran at once", sd.maxActive.Load())
	}
}

func TestJobTimeout(t *testing.T) {
	sd := newSD(t)
	sd.hold = make(chan struct{})
	e := start(t, sd, timeout(300*time.Millisecond))
	begin := time.Now()
	r := e.gen(cat)
	expect(t, "timeout", r, 504)
	if d := time.Since(begin); d > 550*time.Millisecond || !strings.Contains(r.body, "server_error") {
		t.Errorf("504 after %v: %s", d, r.body)
	}
	expect(t, "job still running", e.gen(cat), 429)
	// Upstream never answers: the hard bound cancels it at twice the timeout.
	select {
	case <-sd.cancelled:
		if d := time.Since(begin); d < 550*time.Millisecond {
			t.Errorf("cancelled after only %v", d)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("upstream call never cancelled")
	}
	eventually(t, "slot to free", func() bool { return len(e.g.slot) == 0 })
}

// ---------- upstream failures ----------

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func TestUpstreamErrorsAreNotPassedOn(t *testing.T) {
	var status atomic.Int32
	e := start(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Location", "http://inference:8368/x")
		w.WriteHeader(int(status.Load()))
		fmt.Fprintf(w, "<html>CUDA out of memory at /models/x.gguf %s", body)
	}))
	var logs syncBuffer
	log.SetOutput(&logs)
	defer log.SetOutput(io.Discard)
	for up, want := range map[int]int{500: 502, 503: 502, 400: 502, 401: 502, 403: 502, 302: 502, 429: 429, 200: 502} {
		status.Store(int32(up))
		r := e.gen(`{"prompt":"my secret prompt"}`)
		expect(t, fmt.Sprint("upstream ", up), r, want)
		kind := "server_error"
		if want == 429 {
			kind = "rate_limit_error"
		}
		if !strings.Contains(r.body, kind) || strings.Contains(r.body, "CUDA") || strings.Contains(r.body, "gguf") || r.hdr.Get("Location") != "" {
			t.Errorf("upstream %d leaked or wrong type: %s", up, r.body)
		}
		if want == 429 && r.hdr.Get("Retry-After") == "" {
			t.Error("429 without Retry-After")
		}
	}
	if out := logs.String(); !strings.Contains(out, "CUDA out of memory") || strings.Contains(out, "secret prompt") || strings.Contains(out, testKey) {
		t.Errorf("log: %s", out)
	}
}

func TestBrokenUpstreamResponses(t *testing.T) {
	part := `{"data":[{"b64_json":"` + strings.Repeat("A", 100000)
	for name, raw := range map[string]string{
		"nothing":         "",
		"garbage":         "garbage\r\n\r\n",
		"short length":    "HTTP/1.1 200 OK\r\nContent-Length: 5000000\r\n\r\n" + part,
		"dropped chunk":   "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nfffff\r\n" + part,
		"close-delimited": "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + part,
	} {
		e := start(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			c, _, _ := w.(http.Hijacker).Hijack()
			io.WriteString(c, raw)
			c.Close()
		}))
		r := e.gen(cat)
		expect(t, name, r, 502)
		if !json.Valid([]byte(r.body)) {
			t.Errorf("%s: %.100s", name, r.body)
		}
	}
}

// ---------- process behaviour ----------

func TestRequestLog(t *testing.T) {
	var logs syncBuffer
	log.SetOutput(&logs)
	defer log.SetOutput(io.Discard)
	g := newGateway(testKey, "", 1<<20, 1, time.Second)
	up := httptest.NewServer(newSD(t))
	defer up.Close()
	g.upstream = up.URL
	var ids []string
	for _, c := range [][3]string{
		{"POST", "/v1/images/generations", `{"prompt":"my secret prompt"}`},
		{"POST", "/v1/images/generations", `{}`},
		{"GET", "/nope\nforged", ""},
		{"GET", "/healthz", ""},
	} {
		r := httptest.NewRequest(c[0], "http://x/", strings.NewReader(c[2]))
		r.URL.Path = c[1]
		r.Header.Set("Authorization", "Bearer "+testKey)
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		ids = append(ids, w.Header().Get("X-Request-Id"))
	}
	out := logs.String()
	if strings.Count(out, "\n") != 3 || strings.Contains(out, "secret") || strings.Contains(out, testKey) {
		t.Errorf("log:\n%s", out)
	}
	for _, want := range []string{ids[0], `method="POST" path="/v1/images/generations" status=200`, "bytes=11", ids[1], "status=400", "status=404"} {
		if !strings.Contains(out, want) {
			t.Errorf("log lacks %q:\n%s", want, out)
		}
	}
}

func TestGracefulShutdown(t *testing.T) {
	sd := newSD(t)
	sd.hold = make(chan struct{})
	up := httptest.NewServer(sd)
	defer up.Close()
	g := newGateway(testKey, up.URL, 1<<20, 1, 20*time.Second)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, stop := context.WithCancel(context.Background())
	served := make(chan error, 1)
	go func() { served <- serve(ctx, g.server(), ln, 5*time.Second) }()
	e := env{g, "http://" + ln.Addr().String(), ln.Addr().String()}
	inflight := make(chan reply, 1)
	go func() { inflight <- e.gen(cat) }()
	<-sd.started
	stop()
	eventually(t, "listener to close", func() bool {
		c, err := net.Dial("tcp", e.addr)
		if err == nil {
			c.Close()
		}
		return err != nil
	})
	select {
	case <-served:
		t.Fatal("exited with a request in flight")
	default:
	}
	close(sd.hold)
	expect(t, "in-flight request", <-inflight, 200)
	if err := <-served; err != nil {
		t.Errorf("serve: %v", err)
	}
}

func TestSlowUploadStillGetsAnAnswer(t *testing.T) {
	sd := newSD(t)
	sd.hold = make(chan struct{})
	defer close(sd.hold)
	e := start(t, sd, timeout(200*time.Millisecond), func(_ *gateway, s *http.Server) { s.WriteTimeout = 100 * time.Millisecond })
	for body, want := range map[string]int{`{"prompt":""}`: 400, cat: 504} {
		pr, pw := io.Pipe()
		go func() {
			time.Sleep(300 * time.Millisecond)
			io.WriteString(pw, body)
			pw.Close()
		}()
		r, _ := http.NewRequest("POST", e.url+"/v1/images/generations", pr)
		r.Header.Set("Authorization", "Bearer "+testKey)
		r.Header.Set("Content-Type", "application/json")
		res, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatalf("%s: no answer: %v", body, err)
		}
		res.Body.Close()
		if res.StatusCode != want {
			t.Errorf("%s: got %d, want %d", body, res.StatusCode, want)
		}
	}
}
