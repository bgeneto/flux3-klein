package main

import (
	"bytes"
	"encoding/json"
)

// These read JSON in place. Views into the input are handed out and nothing is
// built, so a body full of keys or elements costs no memory and large base64
// strings are not copied. The input must already be valid JSON (json.Valid).

// each calls f for every member of an object, or element of an array (with a nil
// key). Other values have neither.
func each(v []byte, f func(key, val []byte) error) error {
	i := space(v, 0)
	if i == len(v) || (v[i] != '{' && v[i] != '[') {
		return nil
	}
	object := v[i] == '{'
	for i = space(v, i+1); v[i] != '}' && v[i] != ']'; {
		var key []byte
		if object {
			end := skip(v, i)
			key = v[i:end]
			i = space(v, space(v, end)+1) // past the colon
		}
		end := skip(v, i)
		if err := f(key, v[i:end]); err != nil {
			return err
		}
		if i = space(v, end); v[i] == ',' {
			i = space(v, i+1)
		}
	}
	return nil
}

func space(v []byte, i int) int {
	for i < len(v) && (v[i] == ' ' || v[i] == '\t' || v[i] == '\r' || v[i] == '\n') {
		i++
	}
	return i
}

// skip returns where the value starting at i ends.
func skip(v []byte, i int) int {
	switch v[i] {
	case '"':
		for i++; v[i] != '"'; i++ {
			if v[i] == '\\' {
				i++
			}
		}
		return i + 1
	case '{', '[':
		for depth := 0; ; i++ {
			switch v[i] {
			case '"':
				i = skip(v, i) - 1
			case '{', '[':
				depth++
			case '}', ']':
				if depth--; depth == 0 {
					return i + 1
				}
			}
		}
	}
	for i < len(v) && bytes.IndexByte([]byte(",}] \t\r\n"), v[i]) < 0 {
		i++
	}
	return i
}

// member returns an object's value for a key written without escapes, or nil.
func member(v []byte, name string) (val []byte) {
	_ = each(v, func(k, x []byte) error {
		if len(k) == len(name)+2 && string(k[1:len(k)-1]) == name {
			val = x
		}
		return nil
	})
	return val
}

// text returns a string value, or "" for anything else.
func text(v []byte) (s string) {
	if len(v) > 0 && v[0] == '"' {
		_ = json.Unmarshal(v, &s)
	}
	return s
}

// keyName unquotes an object key; an absurdly long one is only cut short.
func keyName(k []byte) string {
	if len(k) > 512 {
		return string(k[1:65])
	}
	return text(k)
}

// base64Text returns the inside of a non-empty base64 string, or nil. What
// passes can be written back into JSON verbatim.
func base64Text(v []byte) []byte {
	if len(v) < 3 || v[0] != '"' {
		return nil
	}
	v = v[1 : len(v)-1]
	for _, c := range v {
		if !(c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '+' || c == '/' || c == '=') {
			return nil
		}
	}
	return v
}
