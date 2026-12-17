FROM golang:1.24-alpine AS builder

WORKDIR /src
COPY gateway/go.mod ./
COPY gateway/*.go ./
COPY gateway/static ./static

RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /gateway .

FROM alpine:3.21

RUN apk add --no-cache ca-certificates wget && \
    adduser -D -u 10001 appuser

COPY --from=builder /gateway /usr/local/bin/gateway

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["/usr/local/bin/gateway"]
