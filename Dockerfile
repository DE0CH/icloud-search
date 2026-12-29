FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock* ./
COPY migrations ./migrations
COPY src ./src
RUN cargo build --release --bin icloud-search-server --bin icloud-search --bin icloud-indexer

FROM rclone/rclone:1.76.1 AS rclone
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libarchive-tools poppler-utils imagemagick libimage-exiftool-perl libreoffice-writer libreoffice-calc libreoffice-impress fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/icloud-search-server /usr/local/bin/icloud-search-server
COPY --from=builder /app/target/release/icloud-search /usr/local/bin/icloud-search
COPY --from=rclone /usr/local/bin/rclone /usr/local/bin/rclone
COPY --from=builder /app/target/release/icloud-indexer /usr/local/bin/icloud-indexer
USER 65532:65532
EXPOSE 8091
ENTRYPOINT ["/usr/local/bin/icloud-search-server"]
