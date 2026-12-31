package main

// Image headers (before the GPU slot) and pixels (while holding it, one image at
// a time).

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"math"

	_ "golang.org/x/image/webp"
)

type ref struct {
	data             []byte
	format           string // "png", "jpeg" or "webp"
	w, h             int    // as stored
	orientation      int    // EXIF, 1-8
	targetW, targetH int    // after orientation and resampling
}

// decodeConfig reads an image header; a decoder panic is just a bad image.
func decodeConfig(data []byte) (cfg image.Config, format string, ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	return cfg, format, err == nil && (format == "png" || format == "jpeg" || format == "webp")
}

// readHeader checks what an image declares about itself.
func readHeader(f *ref, param string) error {
	cfg, format, ok := decodeConfig(f.data)
	if !ok {
		return badField(param, "reference must be a PNG, JPEG or WebP image")
	}
	w, h := cfg.Width, cfg.Height
	if w < minInputSide || h < minInputSide {
		return badField(param, "reference sides must be at least %d pixels", minInputSide)
	}
	if w > maxInputPixels || h > maxInputPixels || int64(w)*int64(h) > maxInputPixels {
		return tooLarge(param, "reference image exceeds 16 megapixels")
	}
	f.format, f.w, f.h, f.orientation = format, w, h, 1
	switch format {
	case "jpeg":
		f.orientation = exifOrientation(f.data)
	case "webp":
		f.orientation = webpOrientation(f.data)
	}
	return nil
}

// inspect reads a reference's header and decides the dimensions it will be sent at.
func (g *gateway) inspect(f *ref, param string) error {
	if err := readHeader(f, param); err != nil {
		return err
	}
	w, h := f.w, f.h
	if f.orientation >= 5 {
		w, h = h, w
	}
	var ok bool
	if f.targetW, f.targetH, ok = fit(w, h, g.pixels); !ok {
		return badField(param, "image aspect ratio too extreme: long side at most %.3g times the short side", float64(longest(g.pixels))/minSide)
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

// webpOrientation is the same for a WebP's EXIF chunk.
func webpOrientation(b []byte) int {
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WEBP" {
		return 1
	}
	for i := 12; i+8 <= len(b); {
		n := int64(binary.LittleEndian.Uint32(b[i+4:]))
		if n > int64(len(b)-i-8) {
			return 1
		}
		if string(b[i:i+4]) == "EXIF" {
			// Writers disagree on whether the JPEG prefix belongs in the chunk.
			t := bytes.TrimPrefix(b[i+8:i+8+int(n)], []byte("Exif\x00\x00"))
			if len(t) < 8 {
				return 1
			}
			return tiffOrientation(t)
		}
		i += 8 + int(n+n&1)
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

// decode reads all pixels, which rejects corrupt and truncated files.
func decode(f ref, param string) (img image.Image, err error) {
	corrupt := badField(param, "invalid or corrupt image")
	defer func() {
		if recover() != nil {
			img, err = nil, corrupt
		}
	}()
	img, _, e := image.Decode(bytes.NewReader(f.data))
	if e != nil || img.Bounds().Dx() != f.w || img.Bounds().Dy() != f.h {
		return nil, corrupt
	}
	switch m := img.(type) {
	case *image.YCbCr:
		if f.format == "webp" {
			return studioRGB(m, nil, 0), nil
		}
	case *image.NYCbCrA:
		if f.format == "webp" {
			return studioRGB(&m.YCbCr, m.A, m.AStride), nil
		}
	}
	return img, nil
}

// studioRGB converts lossy WebP, whose YCbCr is BT.601 limited range. Go's own
// conversion assumes JPEG's full range, which would wash the colours out.
func studioRGB(m *image.YCbCr, alpha []byte, stride int) *image.NRGBA {
	w, h := m.Rect.Dx(), m.Rect.Dy()
	out := image.NewNRGBA(image.Rect(0, 0, w, h))
	clip := func(v int) uint8 { return uint8(max(0, min(v>>16, 255))) }
	for y := range h {
		for x := range w {
			c := m.COffset(x, y)
			l := 76309*(int(m.Y[m.YOffset(x, y)])-16) + 1<<15
			cb, cr := int(m.Cb[c])-128, int(m.Cr[c])-128
			p := out.Pix[y*out.Stride+x*4:][:4]
			p[0], p[1], p[2], p[3] = clip(l+104597*cr), clip(l-25675*cb-53279*cr), clip(l+132201*cb), 255
			if alpha != nil {
				p[3] = alpha[y*stride+x]
			}
		}
	}
	return out
}

func encodePNG(img image.Image) ([]byte, error) {
	var out bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	err := enc.Encode(&out, img)
	return out.Bytes(), err
}

// upright resizes img, still as stored, so that it is w x h once oriented.
func upright(img image.Image, w, h, orientation int) *image.RGBA {
	if orientation >= 5 {
		w, h = h, w
	}
	return orient(resize(img, w, h), orientation)
}

// conforms reports whether the original file can be sent upstream as it is.
func (f ref) conforms() bool {
	return f.format != "webp" && f.orientation == 1 && f.w == f.targetW && f.h == f.targetH
}

// maskPNG turns OpenAI's mask (transparent = edit) into sd-server's (white =
// edit), in the orientation of the first image and the size of the output.
func maskPNG(f ref, orientation, w, h int) ([]byte, error) {
	img, err := decode(f, "mask")
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	gray := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	row := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
	transparent := false
	for y := range b.Dy() {
		draw.Draw(row, row.Rect, img, image.Pt(b.Min.X, b.Min.Y+y), draw.Src)
		for x := range b.Dx() {
			a := row.Pix[x*4+3]
			gray.Pix[y*gray.Stride+x] = 255 - a
			transparent = transparent || a < 128
		}
	}
	if !transparent {
		return nil, badField("mask", "mask needs an alpha channel with transparent pixels marking the area to edit")
	}
	rgba := upright(gray, w, h, orientation)
	out := image.NewGray(rgba.Rect)
	for i := range out.Pix {
		out.Pix[i] = rgba.Pix[i*4]
	}
	return encodePNG(out)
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
