FROM alpine:3

RUN apk add --no-cache openssh-client
COPY run.sh /run.sh

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=1s \
    CMD ["nc", "-z", "127.0.0.1", "8080"]

CMD ["sh", "/run.sh"]
