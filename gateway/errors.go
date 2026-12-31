package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
)

// apiError is what a client is told, in OpenAI's error shape.
type apiError struct {
	status int
	msg    string
	code   string // "" is sent as null
	param  string // the one field at fault, "" is sent as null
}

func (e apiError) Error() string { return e.msg }

func bad(format string, args ...any) error {
	return apiError{status: http.StatusBadRequest, msg: fmt.Sprintf(format, args...)}
}

// badField is bad with the field at fault named in param.
func badField(param, format string, args ...any) error {
	return apiError{status: http.StatusBadRequest, msg: fmt.Sprintf(format, args...), param: param}
}

func unknownField(name string) error {
	name = fmt.Sprintf("%.64s", name)
	return apiError{http.StatusBadRequest, fmt.Sprintf("unsupported field %q", name), "unknown_parameter", name}
}

func noModel(name string) error {
	return apiError{http.StatusNotFound, fmt.Sprintf("the model %.64q does not exist", name), "model_not_found", "model"}
}

func tooLarge(param, msg string) error {
	return apiError{status: http.StatusRequestEntityTooLarge, msg: msg, param: param}
}

// readError tells an oversize body apart from a broken one.
func readError(err error, msg string) error {
	var limit *http.MaxBytesError
	if errors.As(err, &limit) {
		return tooLarge("", "request body too large")
	}
	return bad("%s", msg)
}

type errorObject struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    *string `json:"code"`
}

func (e apiError) object() errorObject {
	o := errorObject{Message: e.msg, Type: "invalid_request_error"}
	code := e.code
	switch {
	case e.status == http.StatusUnauthorized:
		code = "invalid_api_key"
	case e.status == http.StatusTooManyRequests:
		o.Type, code = "rate_limit_error", "rate_limit_exceeded"
	case e.status >= 500:
		o.Type = "server_error"
	}
	if code != "" {
		o.Code = &code
	}
	if e.param != "" {
		o.Param = &e.param
	}
	return o
}

// asAPIError hides anything that was not written for clients.
func asAPIError(err error) apiError {
	var e apiError
	if !errors.As(err, &e) {
		e = apiError{status: http.StatusInternalServerError, msg: "internal error"}
	}
	return e
}

func failErr(w http.ResponseWriter, err error) {
	e := asAPIError(err)
	if e.status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", "5")
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(e.status)
	_ = json.NewEncoder(w).Encode(map[string]errorObject{"error": e.object()})
}

func fail(w http.ResponseWriter, status int, msg string) {
	failErr(w, apiError{status: status, msg: msg})
}
