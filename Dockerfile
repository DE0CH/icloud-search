FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock* ./
COPY migrations ./migrations
COPY src ./src
RUN cargo build --release --bin icloud-search-server --bin icloud-search

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/icloud-search-server /usr/local/bin/icloud-search-server
COPY --from=builder /app/target/release/icloud-search /usr/local/bin/icloud-search
USER 65532:65532
EXPOSE 8091
ENTRYPOINT ["/usr/local/bin/icloud-search-server"]
