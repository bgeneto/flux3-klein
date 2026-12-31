package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"math/rand"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"
)

func twoRefs(g *gateway, _ *http.Server) { g.refs = 2 }

func TestRequestMapping(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	check := func(what string, r reply, want map[string]string) {
		t.Helper()
		expect(t, what, r, 200)
		f, _ := sd.last()
		for k, v := range want {
			got, present := f[k]
			if (v == "-" && present) || (v != "-" && (got != v || !present)) {
				t.Errorf("%s: %s=%q (sent %v), want %q", what, k, got, present, v)
			}
		}
	}
	for quality, c := range map[string][3]string{
		"": {"-", "-", "medium"}, "auto": {"-", "-", "medium"}, "medium": {"-", "-", "medium"}, "standard": {"-", "-", "medium"},
		"low": {"spectrum", "", "low"}, "high": {"disabled", "-", "high"}, "hd": {"disabled", "-", "high"},
		"xhigh": {"disabled", "-", "high"}, "max": {"disabled", "-", "high"},
	} {
		want := map[string]string{"cache_mode": c[0], "cache_option": c[1]}
		for _, r := range []reply{e.gen(`{"prompt":"a","quality":"` + quality + `"}`), e.edit([]string{"quality", quality}, blank(256, 256))} {
			check("quality "+quality, r, want)
			if !strings.Contains(r.body, `"quality":"`+c[2]+`"`) {
				t.Errorf("quality %q reported as %s", quality, r.body)
			}
		}
	}
	for extra, want := range map[string]map[string]string{
		`"n":10`: {"batch_count": "10"},
		`"output_format":"jpg","output_compression":0`:   {"output_format": "jpeg", "output_compression": "0"},
		`"output_format":"webp","output_compression":55`: {"output_format": "webp", "output_compression": "55"},
		`"output_format":"jpeg"`:                         {"output_format": "jpeg", "output_compression": "100"},
		`"stream":false,"partial_images":0`:              {"preview": "-", "preview_interval": "-", "seed": "-", "strength": "-"},
	} {
		check(extra, e.gen(`{"prompt":"a",`+extra+`}`), want)
	}
	check("multipart numbers", e.edit([]string{"n", "3", "output_format", "webp", "output_compression", "7", "background", "opaque",
		"response_format", "b64_json", "model", "sd-cpp-local"}, blank(256, 256)),
		map[string]string{"batch_count": "3", "output_format": "webp", "output_compression": "7", "init_image": "-", "mask_image": "-"})
}

type imageReply struct {
	Created    int64  `json:"created"`
	Background string `json:"background"`
	Data       []struct {
		B64 string `json:"b64_json"`
	} `json:"data"`
	Format  string `json:"output_format"`
	Size    string `json:"size"`
	Quality string `json:"quality"`
	Usage   usage  `json:"usage"`
}

func TestResponseShape(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd, twoRefs)
	logs := capture(t)
	r := e.gen(`{"prompt":"olá, gato","n":3,"size":"512x768","output_format":"webp","quality":"low"}`)
	expect(t, "generation", r, 200)
	var got imageReply
	if err := json.Unmarshal([]byte(r.body), &got); err != nil {
		t.Fatal(err)
	}
	if got.Background != "opaque" || got.Format != "webp" || got.Size != "512x768" || got.Quality != "low" ||
		time.Since(time.Unix(got.Created, 0)) > time.Minute || len(got.Data) != 3 || got.Data[2].B64 != image64(2) {
		t.Errorf("reply: %s", r.body)
	}
	// 9 runes: 3 text tokens. 512*768/256 = 1536 per image.
	want := usage{Input: 3, InputDetails: tokens{Text: 3}, Output: 4608, OutputDetails: tokens{Image: 4608}, Total: 4611}
	if got.Usage != want {
		t.Errorf("usage %+v", got.Usage)
	}
	for _, key := range []string{`"text_tokens"`, `"image_tokens"`, `"input_tokens_details"`, `"output_tokens_details"`} {
		if !strings.Contains(r.body, key) {
			t.Errorf("usage lacks %s", key)
		}
	}
	if r.hdr.Get("Cache-Control") != "no-store" || r.hdr.Get("Content-Type") != "application/json" || r.hdr.Get("Content-Length") == "" {
		t.Errorf("headers %v", r.hdr)
	}

	r = e.edit(nil, blank(512, 512), blank(256, 256))
	got = imageReply{}
	json.Unmarshal([]byte(r.body), &got)
	want = usage{Input: 1 + 1024 + 256, InputDetails: tokens{1, 1280}, Output: 1024, OutputDetails: tokens{Image: 1024}, Total: 2305}
	if got.Usage != want || got.Size != "512x512" {
		t.Errorf("edit: %s", r.body)
	}
	for _, secret := range []string{"generation_info", "gguf", "/models", "a cat", "job_"} {
		if strings.Contains(r.body, secret) || strings.Contains(logs.String(), secret) {
			t.Errorf("%q leaked", secret)
		}
	}
}

// ---------- WebP ----------

func riffChunk(typ string, data []byte) []byte {
	b := binary.LittleEndian.AppendUint32([]byte(typ), uint32(len(data)))
	if b = append(b, data...); len(data)%2 == 1 {
		b = append(b, 0)
	}
	return b
}

func riff(chunks ...[]byte) []byte {
	body := append([]byte("WEBP"), bytes.Join(chunks, nil)...)
	return append(binary.LittleEndian.AppendUint32([]byte("RIFF"), uint32(len(body))), body...)
}

func vp8x(flags byte, w, h int) []byte {
	w, h = w-1, h-1
	return riffChunk("VP8X", []byte{flags, 0, 0, 0, byte(w), byte(w >> 8), byte(w >> 16), byte(h), byte(h >> 8), byte(h >> 16)})
}

// exifWebP gives the lossless quadrant picture an EXIF chunk.
func exifWebP(orientation byte, prefix bool) []byte {
	tiff := []byte{'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0, 0, 0, 0, 0}
	if prefix {
		tiff = append([]byte("Exif\x00\x00"), tiff...)
	}
	return riff(vp8x(0x08, 512, 256), webpQuad[12:], riffChunk("EXIF", tiff))
}

func nrgba(t *testing.T, data []byte, x, y int) color.NRGBA {
	t.Helper()
	img, format, err := image.Decode(bytes.NewReader(data))
	if err != nil || format != "png" {
		t.Fatalf("forwarded %s: %v", format, err)
	}
	return color.NRGBAModel.Convert(img.At(x, y)).(color.NRGBA)
}

func near(a, b color.NRGBA) bool {
	d := func(x, y uint8) bool { return math.Abs(float64(x)-float64(y)) <= 4 }
	return d(a.R, b.R) && d(a.G, b.G) && d(a.B, b.B) && d(a.A, b.A)
}

func TestWebPReferences(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	for name, c := range map[string]struct {
		data []byte
		size string
		x    int
		want color.NRGBA
	}{
		"lossless":      {webpQuad, "512x256", 20, color.NRGBA{220, 0, 0, 255}},
		"lossy":         {webpRed, "256x256", 20, color.NRGBA{231, 20, 29, 255}},
		"studio white":  {webpWhite, "256x256", 20, color.NRGBA{255, 255, 255, 255}},
		"lossless a":    {webpMask, "256x256", 200, color.NRGBA{10, 200, 30, 255}},
		"lossy a":       {webpLossyAlpha, "256x256", 200, color.NRGBA{10, 200, 30, 255}},
		"lossy a clear": {webpLossyAlpha, "256x256", 20, color.NRGBA{}},
	} {
		expect(t, name, e.edit(nil, c.data), 200)
		f, files := sd.last()
		if f["size"] != c.size || dims(t, files[0]) != c.size {
			t.Errorf("%s: size %s", name, f["size"])
		}
		got := nrgba(t, files[0], c.x, 20) // PNG, never passed through
		if c.want.A == 0 {
			got.R, got.G, got.B = 0, 0, 0
		}
		if !near(got, c.want) {
			t.Errorf("%s: pixel %v, want %v", name, got, c.want)
		}
	}
}

func TestWebPOrientation(t *testing.T) {
	colors := []color.NRGBA{{220, 0, 0, 255}, {0, 220, 0, 255}, {0, 0, 220, 255}, {220, 220, 220, 255}}
	// Which stored quadrant shows at each displayed corner, clockwise from top left.
	want := map[byte][4]int{
		1: {0, 1, 2, 3}, 2: {1, 0, 3, 2}, 3: {2, 3, 0, 1}, 4: {3, 2, 1, 0},
		5: {0, 3, 2, 1}, 6: {3, 0, 1, 2}, 7: {2, 1, 0, 3}, 8: {1, 2, 3, 0},
	}
	sd := newSD(t)
	e := start(t, sd)
	for o := byte(1); o <= 8; o++ {
		for _, prefix := range []bool{false, true} {
			in := exifWebP(o, prefix)
			if got := webpOrientation(in); got != int(o) {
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
			var dw, dh int
			fmt.Sscanf(size, "%dx%d", &dw, &dh)
			for corner, p := range []image.Point{{20, 20}, {dw - 20, 20}, {dw - 20, dh - 20}, {20, dh - 20}} {
				if got := nrgba(t, files[0], p.X, p.Y); !near(got, colors[want[o][corner]]) {
					t.Errorf("orientation %d corner %d: %v", o, corner, got)
				}
			}
		}
	}
}

func TestWebPHostile(t *testing.T) {
	e := start(t, newSD(t))
	// A lossless frame declaring 16383x16383, and a lossy one likewise.
	huge := riffChunk("VP8L", []byte{0x2f, 0xfe, 0xbf, 0xff, 0x0f, 0, 0, 0})
	lossy := riffChunk("VP8 ", []byte{0, 0, 0, 0x9d, 0x01, 0x2a, 0xff, 0x3f, 0xff, 0x3f, 0, 0})
	for name, c := range map[string]struct {
		data []byte
		want int
	}{
		"huge lossless":       {riff(huge), 413},
		"huge lossy":          {riff(lossy), 413},
		"huge canvas":         {riff(vp8x(0, 1<<20, 1<<20), webpQuad[12:]), 400},
		"16 MP canvas":        {riff(vp8x(0, 5000, 5000), webpQuad[12:]), 413},
		"small canvas, big":   {riff(vp8x(0, 64, 64), huge), 400},
		"small canvas, big 2": {riff(vp8x(0, 64, 64), lossy), 400},
		"alpha, big frame":    {riff(vp8x(0x10, 64, 64), riffChunk("ALPH", make([]byte, 64*64+1)), lossy), 400},
		"animated":            {riff(vp8x(0x02, 64, 64), riffChunk("ANIM", make([]byte, 6))), 400},
		"canvas only":         {riff(vp8x(0, 64, 64)), 400},
		"truncated":           {webpRed[:len(webpRed)/2], 400},
		"header only":         {webpRed[:16], 400},
	} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		expect(t, name, e.edit(nil, c.data), c.want)
		runtime.ReadMemStats(&after)
		if n := after.TotalAlloc - before.TotalAlloc; n > 8<<20 {
			t.Errorf("%s: %d bytes allocated", name, n)
		}
	}
	if len(e.g.slot) != 0 {
		t.Error("slot leaked")
	}
}

func TestWebPMalformed(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	seeds := [][]byte{webpQuad, webpRed, webpMask, webpLossyAlpha, exifWebP(6, true)}
	for i := range 4000 {
		b := append([]byte{}, seeds[i%len(seeds)]...)
		if i%3 == 0 {
			b = b[:rng.Intn(len(b)+1)]
		}
		for n := rng.Intn(4) + 1; n > 0 && len(b) > 0; n-- {
			b[rng.Intn(len(b))] = byte(rng.Intn(256))
		}
		if o := webpOrientation(b); o < 1 || o > 8 {
			t.Fatalf("orientation %d from %x", o, b)
		}
		f := ref{data: b}
		if readHeader(&f, "image") == nil && f.w*f.h <= 1<<18 {
			decode(f, "image") // must not panic
		}
	}
}

// ---------- masks ----------

// holed is an opaque picture with the rectangle's alpha set to a.
func holed(w, h int, hole image.Rectangle, a uint8) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Rect, image.NewUniform(color.NRGBA{9, 9, 9, 255}), image.Point{}, draw.Src)
	draw.Draw(img, hole, image.NewUniform(color.NRGBA{9, 9, 9, a}), image.Point{}, draw.Src)
	return pngBytes(img)
}

func (e env) masked(fields []string, mask []byte, files ...[]byte) reply {
	var b bytes.Buffer
	m := multipart.NewWriter(&b)
	m.WriteField("prompt", "x")
	for i := 0; i+1 < len(fields); i += 2 {
		m.WriteField(fields[i], fields[i+1])
	}
	for _, f := range files {
		w, _ := m.CreateFormFile("image[]", "a.bin")
		w.Write(f)
	}
	w, _ := m.CreateFormFile("mask", "mask.png")
	w.Write(mask)
	m.Close()
	return e.do("POST", "/v1/images/edits", m.FormDataContentType(), b.Bytes())
}

// grayAt reads the forwarded mask, which must be an 8-bit gray PNG.
func grayAt(t *testing.T, mask []byte, x, y int) uint8 {
	t.Helper()
	img, err := pngDecode(mask)
	g, ok := img.(*image.Gray)
	if err != nil || !ok {
		t.Fatalf("mask is %T: %v", img, err)
	}
	return g.GrayAt(x, y).Y
}

func pngDecode(b []byte) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(b))
	return img, err
}

func TestMask(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd) // MAX_REFS is 1: the mask does not count
	in := blank(512, 512)
	mask := holed(512, 512, image.Rect(0, 0, 256, 512), 0)

	expect(t, "mask", e.masked(nil, mask, in), 200)
	f, files := sd.last()
	init, out := sd.inpaint()
	if f["strength"] != "1" || f["size"] != "512x512" || len(files) != 1 || !bytes.Equal(init, in) || !bytes.Equal(files[0], in) {
		t.Errorf("inpainting request: %v, %d refs", f, len(files))
	}
	// OpenAI: transparent = edit. sd-server: white = edit.
	if dims(t, out) != "512x512" || grayAt(t, out, 10, 10) != 255 || grayAt(t, out, 500, 10) != 0 {
		t.Errorf("mask polarity: %d %d", grayAt(t, out, 10, 10), grayAt(t, out, 500, 10))
	}
	expect(t, "soft", e.masked(nil, holed(512, 512, image.Rect(0, 0, 256, 512), 100), in), 200)
	if _, out = sd.inpaint(); grayAt(t, out, 10, 10) != 155 {
		t.Errorf("soft mask value %d", grayAt(t, out, 10, 10))
	}
	expect(t, "webp mask", e.masked(nil, webpMask, blank(256, 256)), 200)
	if _, out = sd.inpaint(); grayAt(t, out, 10, 10) != 255 || grayAt(t, out, 200, 10) != 0 {
		t.Error("webp mask")
	}

	// A different output size: mask and initial image follow it, references do not.
	expect(t, "resized", e.masked([]string{"size", "768x768"}, mask, in), 200)
	init, out = sd.inpaint()
	if _, files = sd.last(); dims(t, init) != "768x768" || dims(t, out) != "768x768" || dims(t, files[0]) != "512x512" ||
		grayAt(t, out, 100, 700) != 255 || grayAt(t, out, 700, 700) != 0 {
		t.Errorf("resized: init %s mask %s ref %s", dims(t, init), dims(t, out), dims(t, files[0]))
	}
	for size, want := range map[string]int{"512x528": 200, "528x512": 200, "512x544": 400, "544x512": 400, "768x512": 400, "auto": 200} {
		r := e.masked([]string{"size", size}, mask, in)
		expect(t, size, r, want)
		if want == 400 && (!strings.Contains(r.body, "omit size") || apiErr(t, r)["param"] != "size") {
			t.Errorf("%s: %s", size, r.body)
		}
	}
	// Without a mask any size goes, and with one the default may be rounded.
	expect(t, "unmasked", e.edit([]string{"size", "768x512"}, in), 200)
	expect(t, "large", e.masked(nil, holed(4032, 3024, image.Rect(0, 0, 100, 100), 0), jpegBytes(image.NewGray(image.Rect(0, 0, 4032, 3024)))), 200)
	f, files = sd.last()
	if init, out = sd.inpaint(); dims(t, init) != f["size"] || dims(t, out) != f["size"] || !bytes.Equal(init, files[0]) {
		t.Errorf("large: init %s mask %s size %s", dims(t, init), dims(t, out), f["size"])
	}

	for name, c := range map[string][]byte{
		"other dimensions": holed(512, 256, image.Rect(0, 0, 9, 9), 0),
		"no alpha":         blank(512, 512),
		"nothing clear":    holed(512, 512, image.Rect(0, 0, 0, 0), 0),
		"barely clear":     holed(512, 512, image.Rect(0, 0, 512, 512), 200),
		"jpeg":             jpegBytes(image.NewGray(image.Rect(0, 0, 512, 512))),
		"not an image":     []byte("nope"),
		"truncated":        mask[:len(mask)/2],
	} {
		r := e.masked(nil, c, in)
		expect(t, name, r, 400)
		if apiErr(t, r)["param"] != "mask" {
			t.Errorf("%s: %s", name, r.body)
		}
	}
	b, ct := form([]string{"prompt", "x", "mask", "a", "mask", "b"}, in)
	expect(t, "two masks", e.do("POST", "/v1/images/edits", ct, b), 400)
	expect(t, "over 12 MiB", e.masked(nil, make([]byte, maxImage+1), in), 413)
	if len(e.g.slot) != 0 {
		t.Error("slot leaked")
	}
}

// The mask has the first image's stored dimensions and follows its orientation.
func TestMaskOrientation(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd)
	mask := holed(512, 256, image.Rect(0, 0, 128, 64), 0) // stored top left
	for o, corner := range map[byte]image.Point{
		1: {0, 0}, 2: {1, 0}, 3: {1, 1}, 4: {0, 1}, 5: {0, 0}, 6: {1, 0}, 7: {1, 1}, 8: {0, 1},
	} {
		expect(t, "oriented", e.masked(nil, mask, withExif(jpegBytes(image.NewGray(image.Rect(0, 0, 512, 256))), o, false)), 200)
		w, h := 512, 256
		if o >= 5 {
			w, h = 256, 512
		}
		_, out := sd.inpaint()
		if dims(t, out) != fmt.Sprintf("%dx%d", w, h) {
			t.Fatalf("orientation %d: mask %s", o, dims(t, out))
		}
		for _, c := range []image.Point{{0, 0}, {1, 0}, {1, 1}, {0, 1}} {
			want := uint8(0)
			if c == corner {
				want = 255
			}
			if got := grayAt(t, out, 5+c.X*(w-10), 5+c.Y*(h-10)); got != want {
				t.Errorf("orientation %d corner %v: %d, want %d", o, c, got, want)
			}
		}
	}
}

// ---------- JSON edits ----------

func dataOf(b []byte) string {
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(b)
}

func (e env) editJSON(body string) reply {
	return e.do("POST", "/v1/images/edits", "application/json", []byte(body))
}

func TestJSONEdits(t *testing.T) {
	sd := newSD(t)
	e := start(t, sd, twoRefs)
	a, b := blank(512, 512), jpegBytes(image.NewRGBA(image.Rect(0, 0, 256, 256)))
	mask := holed(512, 512, image.Rect(0, 0, 256, 512), 0)
	obj := func(url string) string { return `{"image_url":"` + url + `"}` }

	r := e.editJSON(`{"prompt":"x","images":[` + obj(dataOf(a)) + `,` + obj(dataOf(b)) + `],"n":2,"seed":5,"user":null}`)
	expect(t, "two images", r, 200)
	f, files := sd.last()
	if len(files) != 2 || !bytes.Equal(files[0], a) || !bytes.Equal(files[1], b) || f["batch_count"] != "2" || f["seed"] != "5" || f["size"] != "512x512" {
		t.Errorf("forwarded %v, %d refs", f, len(files))
	}
	expect(t, "mask", e.editJSON(`{"prompt":"x","images":[`+obj(dataOf(a))+`],"mask":`+obj(dataOf(mask))+`}`), 200)
	if _, out := sd.inpaint(); grayAt(t, out, 10, 10) != 255 {
		t.Error("JSON mask not applied")
	}
	// Slashes escaped as \/ (PHP does), line breaks, and a charset parameter.
	wrapped := base64.StdEncoding.EncodeToString(b)
	wrapped = strings.ReplaceAll(wrapped[:64]+`\n`+wrapped[64:], "/", `\/`)
	expect(t, "escaped", e.editJSON(`{"prompt":"x","images":[`+obj(`DATA:image\/jpeg;name=a;BASE64,`+wrapped)+`],"mask":null}`), 200)
	if _, files = sd.last(); !bytes.Equal(files[0], b) {
		t.Error("escaped base64 decoded wrongly")
	}

	logs := capture(t)
	for name, c := range map[string]struct {
		body, param, says string
		code              int
	}{
		"http":        {`"images":[` + obj("http://169.254.169.254/x.png") + `]`, "images", "data: URL", 400},
		"https":       {`"images":[` + obj("https://example.com/x.png") + `]`, "images", "not fetched", 400},
		"file":        {`"images":[` + obj("file:///run/secrets/api_key") + `]`, "images", "data: URL", 400},
		"bare base64": {`"images":[` + obj("iVBORw0KGgo=") + `]`, "images", "data: URL", 400},
		"not base64":  {`"images":[` + obj("data:image/png,abc") + `]`, "images", "data: URL", 400},
		"bad base64":  {`"images":[` + obj("data:image/png;base64,!!!!") + `]`, "images", "base64", 400},
		"not image":   {`"images":[` + obj("data:image/png;base64,AAAA") + `]`, "images", "PNG", 400},
		"file_id":     {`"images":[{"file_id":"file-1"}]`, "images", "file_id", 400},
		"both":        {`"images":[{"image_url":"` + dataOf(a) + `","file_id":"f"}]`, "images", "file_id", 400},
		"mask url":    {`"images":[` + obj(dataOf(a)) + `],"mask":` + obj("https://example.com/m.png"), "mask", "data: URL", 400},
		"mask file":   {`"images":[` + obj(dataOf(a)) + `],"mask":{"file_id":"f"}`, "mask", "file_id", 400},
		"mask string": {`"images":[` + obj(dataOf(a)) + `],"mask":"x"`, "mask", "image_url", 400},
		"none":        {`"n":1`, "images", "at least one", 400},
		"empty":       {`"images":[]`, "images", "at least one", 400},
		"null":        {`"images":null`, "images", "at least one", 400},
		"not array":   {`"images":` + obj(dataOf(a)), "images", "array", 400},
		"string item": {`"images":["` + dataOf(a) + `"]`, "images", "objects", 400},
		"null item":   {`"images":[null]`, "images", "objects", 400},
		"no url":      {`"images":[{}]`, "images", "image_url", 400},
		"url number":  {`"images":[{"image_url":1}]`, "images", "image_url", 400},
		"unknown key": {`"images":[{"image_url":"x","detail":"high"}]`, "images.detail", "detail", 400},
		"singular":    {`"image":"x"`, "image", "unsupported", 400},
		"too many":    {`"images":[` + obj(dataOf(a)) + `,` + obj(dataOf(a)) + `,` + obj(dataOf(a)) + `]`, "images", "too many", 400},
		"over 12 MiB": {`"images":[` + obj(dataOf(padded(a, maxImage+1))) + `]`, "images", "12 MiB", 413},
		"body cap":    {`"images":[` + obj(dataOf(padded(a, 9<<20))) + `,` + obj(dataOf(padded(a, 9<<20))) + `]`, "", "too large", 413},
	} {
		r := e.editJSON(`{"prompt":"my secret prompt",` + c.body + `}`)
		expect(t, name, r, c.code)
		got := apiErr(t, r)
		if p, _ := got["param"].(string); p != c.param || !strings.Contains(r.body, c.says) {
			t.Errorf("%s: %.300s", name, r.body)
		}
	}
	expect(t, "12 MiB exactly", e.editJSON(`{"prompt":"x","images":[`+obj(dataOf(padded(a, maxImage)))+`]}`), 200)
	if strings.Contains(logs.String(), "secret") {
		t.Error("prompt logged")
	}
}

// A body full of elements or keys must not be expanded in memory.
func TestJSONEditBombs(t *testing.T) {
	g := newGateway(testKey, "http://unused.invalid", 1<<20, 2, time.Second)
	const size = 16 << 20
	var keys strings.Builder
	for i := 0; keys.Len() < size; i++ {
		fmt.Fprintf(&keys, `,"k%d":0`, i)
	}
	for name, body := range map[string]string{
		"elements":   `{"prompt":"x","images":[` + strings.Repeat("{},", size/3) + `{}]}`,
		"keys":       `{"prompt":"x"` + keys.String() + `}`,
		"image keys": `{"prompt":"x","images":[{"a":0` + keys.String() + `}]}`,
		"mask keys":  `{"prompt":"x","mask":{"a":0` + keys.String() + `}}`,
		"ignored":    `{"prompt":"","user":[` + strings.Repeat("{},", size/3) + `{}]}`,
		"prompt":     `{"prompt":"` + strings.Repeat("a", size) + `"}`,
		"nesting":    `{"prompt":"x","user":` + strings.Repeat("[", size),
	} {
		r := httptest.NewRequest("POST", "/v1/images/edits", strings.NewReader(body))
		r.Header.Set("Authorization", "Bearer "+testKey)
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		g.ServeHTTP(w, r)
		runtime.ReadMemStats(&after)
		if w.Code != 400 {
			t.Errorf("%s: status %d %.200s", name, w.Code, w.Body.String())
		}
		// The body itself, read into one buffer, and little else.
		if n := after.TotalAlloc - before.TotalAlloc; n > uint64(len(body))+1<<20 {
			t.Errorf("%s: %d bytes allocated for a body of %d", name, n, len(body))
		}
	}
}

// ---------- models and error shape ----------

func TestModels(t *testing.T) {
	e := start(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("upstream asked for models")
	}))
	const object = `{"id":"flux3-klein","object":"model","created":1767139200,"owned_by":"black-forest-labs"}`
	for path, want := range map[string]string{
		"/v1/models": `{"object":"list","data":[` + object + `]}`, "/v1/models/flux3-klein": object, "/v1/models/sd-cpp-local": object,
	} {
		r := e.do("GET", path, "", nil)
		if r.code != 200 || strings.TrimSpace(r.body) != want {
			t.Errorf("%s: %d %s", path, r.code, r.body)
		}
	}
	for _, path := range []string{"/v1/models/dall-e-2", "/v1/models/", "/v1/models/flux3-klein/x"} {
		r := e.do("GET", path, "", nil)
		expect(t, path, r, 404)
		if apiErr(t, r)["code"] != "model_not_found" {
			t.Errorf("%s: %s", path, r.body)
		}
	}
	expect(t, "post", e.do("POST", "/v1/models/flux3-klein", "", nil), 405)
	expect(t, "no key", e.do("GET", "/v1/models/flux3-klein", "", nil, "Authorization", ""), 401)
}

func TestErrorShape(t *testing.T) {
	e := start(t, newSD(t))
	generations := func(body string) reply { return e.gen(body) }
	for name, c := range map[string]struct {
		r           reply
		code        int
		kind        string
		param, what any
	}{
		"auth":    {e.do("GET", "/v1/models", "", nil, "Authorization", "Bearer no"), 401, "invalid_request_error", nil, "invalid_api_key"},
		"model":   {generations(`{"prompt":"a","model":"dall-e-3"}`), 404, "invalid_request_error", "model", "model_not_found"},
		"unknown": {generations(`{"prompt":"a","foo":1}`), 400, "invalid_request_error", "foo", "unknown_parameter"},
		"field":   {generations(`{"prompt":"a","n":0}`), 400, "invalid_request_error", "n", nil},
		"prompt":  {generations(`{}`), 400, "invalid_request_error", "prompt", nil},
		"path":    {e.do("GET", "/v1/nope", "", nil), 404, "invalid_request_error", nil, nil},
		"method":  {e.do("GET", "/v1/images/edits", "", nil), 405, "invalid_request_error", nil, nil},
		"json":    {generations(`x`), 400, "invalid_request_error", nil, nil},
	} {
		expect(t, name, c.r, c.code)
		got := apiErr(t, c.r)
		if got["type"] != c.kind || got["param"] != c.param || got["code"] != c.what || got["message"] == "" {
			t.Errorf("%s: %s", name, c.r.body)
		}
	}
}
