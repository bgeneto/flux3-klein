package main

// Request parsing and validation. All of it is cheap: it runs before the GPU
// slot is taken and decodes no pixels.

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"unicode/utf8"
)

type job struct {
	edit          bool
	prompt        string
	n             int
	width, height int
	format        string // png, jpeg or webp
	compression   int
	quality       string // as reported back
	cacheMode     string // "" leaves the server's default
	seed          *uint64
	stream        bool
	partials      int
	refs          []ref
	mask          *ref
	refTokens     int // image input tokens
}

func (j *job) size() string { return fmt.Sprintf("%dx%d", j.width, j.height) }

// input is a request body taken apart, not yet validated.
type input struct {
	fields map[string]string
	refs   []ref
	mask   []byte
}

func ignoredField(name string) bool {
	switch name {
	case "style", "user", "safety_identifier", "moderation", "input_fidelity":
		return true
	}
	return false
}

func knownField(name string) bool {
	switch name {
	case "prompt", "model", "n", "size", "quality", "output_format", "output_compression",
		"background", "response_format", "stream", "partial_images", "seed":
		return true
	}
	return ignoredField(name)
}

// jsonField records a top-level member the way multipart would have given it.
func jsonField(fields map[string]string, name string, v []byte) error {
	if !knownField(name) {
		return unknownField(name)
	}
	delete(fields, name) // the last of duplicate keys wins
	if ignoredField(name) || string(v) == "null" {
		return nil
	}
	switch name {
	case "n", "seed", "stream", "partial_images", "output_compression": // keep the literal, so strings are rejected
		if len(v) > 32 {
			v = []byte("too long")
		}
		fields[name] = string(v)
	default:
		if v[0] != '"' {
			return badField(name, "field %q must be a string", name)
		}
		if len(v) > 6*maxField+2 { // no escape is longer than six bytes
			return badField(name, "field %q is too long", name)
		}
		fields[name] = text(v)
	}
	return nil
}

// readJSON takes apart a generation request, or a JSON edit with data: URLs.
func (g *gateway) readJSON(w http.ResponseWriter, r *http.Request, edit bool) (*input, error) {
	limit := int64(maxJSON)
	if edit {
		limit = maxBody
	}
	body := http.MaxBytesReader(w, r.Body, limit)
	var data []byte
	var err error
	if n := r.ContentLength; n > 0 && n <= limit {
		data = make([]byte, n) // no regrowth: up to 8 bodies are held at once
		_, err = io.ReadFull(body, data)
	} else {
		data, err = io.ReadAll(body)
	}
	if err != nil {
		return nil, readError(err, "could not read request body")
	}
	if !utf8.Valid(data) {
		return nil, bad("request body, including prompt, must be valid UTF-8")
	}
	if i := space(data, 0); !json.Valid(data) || data[i] != '{' {
		return nil, bad("request body must be a single JSON object")
	}
	in := &input{fields: map[string]string{}}
	var images, mask []byte // views into data
	err = each(data, func(k, v []byte) error {
		switch name := keyName(k); {
		case edit && name == "images":
			images = v
		case edit && name == "mask":
			mask = v
		default:
			return jsonField(in.fields, name, v)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if images != nil && string(images) != "null" {
		if images[0] != '[' {
			return nil, badField("images", `images must be an array of {"image_url": "data:..."}`)
		}
		err = each(images, func(_, v []byte) error {
			if len(in.refs) == g.refs {
				return badField("images", "too many reference images (maximum %d)", g.refs)
			}
			b, err := imageObject(v, "images")
			in.refs = append(in.refs, ref{data: b})
			return err
		})
		if err != nil {
			return nil, err
		}
	}
	if mask != nil && string(mask) != "null" {
		if in.mask, err = imageObject(mask, "mask"); err != nil {
			return nil, err
		}
	}
	return in, nil // data, with the encoded images, is garbage from here
}

// imageObject decodes {"image_url": "data:..."}.
func imageObject(v []byte, param string) ([]byte, error) {
	if v[0] != '{' {
		return nil, badField(param, `%s takes objects such as {"image_url": "data:..."}`, param)
	}
	var url []byte
	fileID := false
	err := each(v, func(k, x []byte) error {
		switch name := keyName(k); name {
		case "image_url":
			url = x
		case "file_id":
			fileID = string(x) != "null"
		default:
			return unknownField(param + "." + name)
		}
		return nil
	})
	switch {
	case err != nil:
		return nil, err
	case fileID:
		return nil, badField(param, "file_id is not supported; send the image as a data: URL in image_url")
	case len(url) < 2 || url[0] != '"':
		return nil, badField(param, "image_url is required and must be a data: URL string")
	}
	return dataURL(url, param)
}

// dataURL decodes a quoted data: URL. Other schemes are refused: fetching them
// would let clients reach into the private network (SSRF).
func dataURL(quoted []byte, param string) ([]byte, error) {
	s := quoted[1 : len(quoted)-1]
	if bytes.IndexByte(s, '\\') >= 0 { // some encoders write / as \/
		s = []byte(text(quoted))
	}
	meta, payload, found := bytes.Cut(s, []byte(","))
	if !found || len(meta) > 200 || !strings.HasPrefix(strings.ToLower(string(meta)), "data:") ||
		!strings.HasSuffix(strings.ToLower(string(meta)), ";base64") {
		return nil, badField(param, "image_url must be a data: URL (data:image/png;base64,...); remote URLs are not fetched")
	}
	if len(payload) > 2*base64.StdEncoding.EncodedLen(maxImage) {
		return nil, tooLarge(param, "image larger than 12 MiB")
	}
	out := make([]byte, base64.StdEncoding.DecodedLen(len(payload)))
	n, err := base64.StdEncoding.Decode(out, payload)
	if err != nil {
		return nil, badField(param, "image_url holds invalid base64")
	}
	if n > maxImage {
		return nil, tooLarge(param, "image larger than 12 MiB")
	}
	return out[:n], nil
}

func (g *gateway) readMultipart(w http.ResponseWriter, r *http.Request) (*input, error) {
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	mr, err := r.MultipartReader()
	if err != nil {
		return nil, bad("expected multipart/form-data or application/json")
	}
	in := &input{fields: map[string]string{}}
	seen := map[string]bool{}
	for {
		p, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, readError(err, "invalid multipart body")
		}
		name := p.FormName()
		image := name == "image" || name == "image[]"
		limit := maxField
		switch {
		case image:
			name = "image" // the param of errors, for image[] too
			if len(in.refs) == g.refs {
				return nil, badField("image", "too many reference images (maximum %d)", g.refs)
			}
			limit = maxImage
		case name == "mask":
			limit = maxImage
		case !knownField(name):
			return nil, unknownField(name)
		}
		if !image {
			if seen[name] {
				return nil, badField(name, "duplicate field %q", name)
			}
			seen[name] = true
		}
		data, err := io.ReadAll(io.LimitReader(p, int64(limit)+1))
		if err != nil {
			return nil, readError(err, "invalid multipart body")
		}
		if len(data) > limit {
			if limit == maxImage {
				return nil, tooLarge(name, "image larger than 12 MiB")
			}
			return nil, badField(name, "field %q is too long", name)
		}
		switch {
		case image:
			in.refs = append(in.refs, ref{data: data})
		case len(data) == 0: // empty means default
		case name == "mask":
			in.mask = data
		case !ignoredField(name):
			in.fields[name] = string(data)
		}
	}
	// The cap also covers anything after the closing boundary.
	if _, err := io.Copy(io.Discard, r.Body); err != nil {
		return nil, readError(err, "invalid multipart body")
	}
	return in, nil
}

func digits(s string) (uint64, bool) {
	n, err := strconv.ParseUint(s, 10, 64) // no sign, space or separator
	return n, err == nil
}

// parseSize checks an output size.
func (g *gateway) parseSize(s string) (int, int, bool) {
	a, b, found := strings.Cut(s, "x")
	w, okW := digits(a)
	h, okH := digits(b)
	valid := func(v uint64) bool { return v >= minSide && v <= maxSide && v%16 == 0 }
	if !found || !okW || !okH || !valid(w) || !valid(h) || w*h > uint64(g.pixels) {
		return 0, 0, false
	}
	return int(w), int(h), true
}

// promptOK rejects the markup sd-server interprets inside prompts.
func promptOK(s string) bool {
	low := strings.ToLower(s)
	return strings.TrimSpace(s) != "" && len(s) <= maxField &&
		!strings.Contains(low, "sd_cpp_extra_args") && !strings.Contains(low, "<image:") && !strings.Contains(low, "<lora:")
}

// options validates every field that does not depend on the images.
func (j *job) options(f map[string]string) error {
	j.prompt = f["prompt"]
	if !utf8.ValidString(j.prompt) {
		return badField("prompt", "prompt must be valid UTF-8")
	}
	if !promptOK(j.prompt) {
		return badField("prompt", "invalid prompt: required, at most %d bytes, without <sd_cpp_extra_args>, <image: or <lora: markup", maxField)
	}
	if m := f["model"]; m != "" && m != modelID && m != modelAlias {
		return noModel(m)
	}

	// number reads an optional integer field.
	number := func(name string, def, lo, hi int) (int, error) {
		s := f[name]
		if s == "" {
			return def, nil
		}
		n, ok := digits(s)
		if !ok || n < uint64(lo) || n > uint64(hi) {
			return 0, badField(name, "%s must be an integer from %d to %d", name, lo, hi)
		}
		return int(n), nil
	}
	var err error
	if j.n, err = number("n", 1, 1, maxN); err != nil {
		return err
	}
	if j.partials, err = number("partial_images", 0, 0, maxPartials); err != nil {
		return err
	}
	if j.compression, err = number("output_compression", 100, 0, 100); err != nil {
		return err
	}

	switch f["stream"] {
	case "", "false":
		if j.partials > 0 {
			return badField("partial_images", "partial_images requires stream=true")
		}
	case "true":
		j.stream = true
	default:
		return badField("stream", "stream must be a boolean")
	}
	switch f["quality"] {
	case "", "auto", "medium", "standard":
		j.quality = "medium"
	case "low":
		j.quality, j.cacheMode = "low", "spectrum"
	case "high", "hd", "xhigh", "max":
		j.quality, j.cacheMode = "high", "disabled"
	default:
		return badField("quality", "quality must be auto, low, medium or high")
	}
	switch f["response_format"] {
	case "", "b64_json":
	case "url":
		return badField("response_format", "response_format url is not supported: images are returned as base64 in b64_json")
	default:
		return badField("response_format", "response_format must be b64_json")
	}
	switch j.format = f["output_format"]; j.format {
	case "":
		j.format = "png"
	case "jpg":
		j.format = "jpeg"
	case "png", "jpeg", "webp":
	default:
		return badField("output_format", "output_format must be png, jpeg or webp")
	}
	if j.format == "png" && j.compression < 100 {
		return badField("output_compression", "output_compression below 100 requires output_format jpeg or webp")
	}
	switch f["background"] {
	case "", "auto", "opaque":
	case "transparent":
		return badField("background", "transparent background is not supported by this model")
	default:
		return badField("background", "background must be auto or opaque")
	}
	if s := f["seed"]; s != "" {
		n, ok := digits(s)
		if !ok || n > maxSeed {
			return badField("seed", "seed must be an integer from 0 to %d", uint64(maxSeed))
		}
		j.seed = &n
	}
	return nil
}

// parse validates a whole request without decoding any pixels.
func (g *gateway) parse(w http.ResponseWriter, r *http.Request, edit bool) (*job, error) {
	ct, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
	var in *input
	var err error
	imageParam := "image"
	switch {
	case ct == "application/json":
		in, err = g.readJSON(w, r, edit)
		imageParam = "images"
	case edit:
		in, err = g.readMultipart(w, r)
	default:
		err = bad("expected application/json")
	}
	if err != nil {
		return nil, err
	}

	j := &job{edit: edit, refs: in.refs}
	if err := j.options(in.fields); err != nil {
		return nil, err
	}
	if edit {
		if len(j.refs) == 0 {
			return nil, badField(imageParam, "at least one image is required")
		}
		for i := range j.refs {
			if err := g.inspect(&j.refs[i], imageParam); err != nil {
				return nil, err
			}
			j.refTokens += j.refs[i].targetW * j.refs[i].targetH / pixelsPerToken
		}
		if in.mask != nil {
			j.mask = &ref{data: in.mask}
			if err := readHeader(j.mask, "mask"); err != nil {
				return nil, err
			}
			if j.mask.format == "jpeg" {
				return nil, badField("mask", "mask must be a PNG or WebP image with an alpha channel")
			}
			if j.mask.w != j.refs[0].w || j.mask.h != j.refs[0].h {
				return nil, badField("mask", "mask must have the same dimensions as the first image")
			}
		}
	}
	return j, g.outputSize(j, in.fields["size"])
}

// outputSize resolves size: the default, or for edits that of the first image.
func (g *gateway) outputSize(j *job, size string) error {
	given := size != "" && size != "auto"
	if !given {
		if j.edit {
			size = fmt.Sprintf("%dx%d", j.refs[0].targetW, j.refs[0].targetH)
		} else {
			size = g.defaultSize
		}
	}
	var ok bool
	if j.width, j.height, ok = g.parseSize(size); !ok {
		return badField("size", "size must be WIDTHxHEIGHT, multiples of 16 from %d to %d per side, at most %d pixels", minSide, maxSide, g.pixels)
	}
	// A mask is stretched over the output, so the shapes must roughly agree.
	if given && j.mask != nil {
		w, h := j.refs[0].w, j.refs[0].h
		if j.refs[0].orientation >= 5 {
			w, h = h, w
		}
		if math.Abs(math.Log(float64(j.width)*float64(h)/(float64(j.height)*float64(w)))) > math.Log(1.05) {
			return badField("size", "with a mask, size must keep the aspect ratio of the first image; omit size")
		}
	}
	return nil
}
