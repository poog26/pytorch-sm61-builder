FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates \
    cmake \
    distcc \
    g++-13 \
    gcc-13 \
    git \
    libjpeg-dev \
    libomp-dev \
    libopenblas-dev \
    libpng-dev \
    libwebp-dev \
    lld \
    ninja-build \
    pkg-config \
    python3-pip \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/nvcc-limit /usr/local/bin/nvcc-limit
COPY build.sh /usr/local/bin/build-sm61.sh
RUN chmod +x /usr/local/bin/nvcc-limit /usr/local/bin/build-sm61.sh

WORKDIR /build
ENTRYPOINT ["/usr/local/bin/build-sm61.sh"]
