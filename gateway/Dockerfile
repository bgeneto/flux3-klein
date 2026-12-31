FROM golang:1.25-alpine AS build
WORKDIR /src
COPY main.go main_test.go .
RUN CGO_ENABLED=0 go test main.go main_test.go && CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /gateway main.go
FROM scratch
COPY --from=build /gateway /gateway
USER 1000:1000
ENTRYPOINT ["/gateway"]
