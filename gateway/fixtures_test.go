package main

import "encoding/base64"

// Small WebP files made with libwebp (Pillow); there is no Go encoder.
var (
	// 512x256 lossless: red, green, blue, grey quadrants, clockwise from top left.
	webpQuad = fixture("UklGRkoAAABXRUJQVlA4TD0AAAAv/8E/AB8gEEiG2Z8osOEWCCTD7E8UzPxHZA/AINtIL/mSL/kAA2hE/yfg8pvnP/7jP4L7/OT5j//4j+AAAA==")
	// 256x256 lossy (VP8), solid (230, 20, 30); libwebp decodes it as (231, 20, 29).
	webpRed = fixture("UklGRsQAAABXRUJQVlA4ILgAAABQEQCdASoAAQABPhkMhUIhBAUABABhLS3cLtYj24D8APwAAAJ7APfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOFAA/v/LlP//+3ZpjH7+8T///1/P/X8/9fz/+vgAAAAAAAAAAAAA")
	// 256x256 lossy, solid white.
	webpWhite = fixture("UklGRqgAAABXRUJQVlA4IJwAAACQEACdASoAAQABPhkMhUIhBAUABABhLS3cLtYjaAE9gHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snCgA/v/3RYAAAAAAAAAAAAA=")
	// 256x256 lossless, the left half fully transparent.
	webpMask = fixture("UklGRiwAAABXRUJQVlA4TB8AAAAv/8A/EA8wyKMwHvMfhxASEP6fFk0Q0f8JIJv33+ADAA==")
	// The same picture, lossy with an alpha chunk (VP8X, ALPH, VP8).
	webpLossyAlpha = fixture("UklGRvQAAABXRUJQVlA4WAoAAAAQAAAA/wAA/wAAQUxQSBcAAAABDzD/ERFCSED4f1o0QUT/J4Bs3n+DDwBWUDggtgAAAFARAJ0BKgABAAE+GQyFQiEEBQAEAGEtLdwu1iPbgPwA/QAAAnsA99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk4UAD+/vBf///TZPFXjP/ps3///FuH1uMB/4rEAAAAAAAAAAAA")
)

func fixture(s string) []byte {
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		panic(err)
	}
	return b
}
