# syntax=docker/dockerfile:1
#
# rustracer worker image — builds the renderer WITH OIDN denoising.
# The `oidn` crate's -sys package compiles the OpenImageDenoise C++ library
# from source, so the build stage needs cmake + a C++ compiler.
#
# Build:  docker build -t rustracer:worker .
# Run:    docker run --rm -v $PWD/scenes:/work/scenes:ro rustracer:worker \
#           --render --scene scenes/702531654.toml --preset preview --output out.png
#
# The 368 MB of HDR env maps in scenes/assets are deliberately NOT baked in;
# mount them (or fetch them from the S3 bucket into the mounted volume).

FROM rust:1.85-bookworm AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake g++ git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked --features denoise

FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libstdc++6 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/target/release/rustracer /usr/local/bin/rustracer
WORKDIR /work
ENTRYPOINT ["rustracer"]
CMD ["--help"]
