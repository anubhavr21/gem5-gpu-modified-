# =========================================
# gem5-gpu Discrete Build Dockerfile
# Ubuntu 18.04 + GCC-5 + Python2 + SCons 2.5.1
# CUDA 5.0 + Protobuf 2.6.1
# Compatible with 2014-2015 gem5-gpu + gpgpu-sim branches
# =========================================

FROM ubuntu:18.04
ENV DEBIAN_FRONTEND=noninteractive

# =========================
# Base setup + CUDA 5.0
# =========================
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates gnupg wget curl libxi6 libxmu6 perl && \
    rm -rf /var/lib/apt/lists/*

# Install CUDA 5.0 toolkit and samples from legacy runfile
RUN set -eux; \
    urls="https://developer.download.nvidia.com/compute/cuda/5_0/rel/installers/cuda_5.0.35_linux_64.run"; \
    for url in $urls; do \
      if wget -O /tmp/cuda_legacy.run "$url"; then \
        break; \
      fi; \
    done; \
    test -f /tmp/cuda_legacy.run; \
    chmod +x /tmp/cuda_legacy.run; \
    /tmp/cuda_legacy.run --silent --toolkit --samples --override; \
    ln -sf /usr/local/cuda-5.0 /usr/local/cuda; \
    rm -f /tmp/cuda_legacy.run

# Relocate CUDA sample sources to /opt for convenience
RUN if [ -x /usr/local/cuda-5.0/bin/cuda-install-samples-5.0.sh ]; then \
    /usr/local/cuda-5.0/bin/cuda-install-samples-5.0.sh /opt && \
    rm -rf /root/NVIDIA_CUDA-5.0_Samples; \
else \
    echo "cuda-install-samples-5.0.sh not found; unable to install CUDA samples"; \
    exit 1; \
fi

ENV CUDA_INSTALL_PATH=/usr/local/cuda
ENV CUDAHOME=/opt/NVIDIA_CUDA-5.0_Samples
ENV PATH=/usr/local/cuda/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64

# =========================
# Toolchain + Build deps
# =========================
RUN apt-get update && apt-get install -y --no-install-recommends \
    git vim gdb build-essential m4 zlib1g-dev \
    python python-dev python-setuptools \
    libgoogle-perftools-dev libboost-all-dev \
    pkg-config flex bison swig \
    gcc-5 g++-5 autoconf automake libtool unzip && \
    rm -rf /var/lib/apt/lists/*

# Set GCC-5 as default host compiler
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-5 50 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-5 50

# =========================
# SCons 2.5.1 (Python2)
# =========================
RUN wget -O /tmp/scons-2.5.1.tar.gz https://sourceforge.net/projects/scons/files/scons/2.5.1/scons-2.5.1.tar.gz/download && \
    tar -xf /tmp/scons-2.5.1.tar.gz -C /tmp && \
    cd /tmp/scons-2.5.1 && python setup.py install && \
    rm -rf /tmp/scons-2.5.1*

# =========================
# Protobuf 2.6.1 (era-correct)
# =========================
WORKDIR /tmp
RUN wget https://github.com/protocolbuffers/protobuf/releases/download/v2.6.1/protobuf-2.6.1.tar.gz && \
    tar -xf protobuf-2.6.1.tar.gz && \
    cd protobuf-2.6.1 && \
    ./configure --prefix=/usr && \
    make -j$(nproc) && \
    make install && \
    ldconfig && \
    cd .. && rm -rf protobuf-2.6.1*
RUN protoc --version   # sanity check (should print libprotoc 2.6.1)

# =========================
# Clone Repositories
# =========================
WORKDIR /opt
RUN git clone --depth 1 --branch gem5-gpu https://github.com/gem5-gpu/gem5.git gem5 && \
    git clone --depth 1 --recursive --branch gem5-gpu https://github.com/gem5-gpu/gpgpu-sim_distribution.git gpgpu-sim && \
    git clone --depth 1 https://github.com/gem5-gpu/gem5-gpu.git

ENV GPGPUSIM_ROOT=/opt/gpgpu-sim
ENV PATH=${GPGPUSIM_ROOT}/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${GPGPUSIM_ROOT}/lib

# =========================
# Build gem5 with GPGPU-Sim
# =========================
WORKDIR /opt/gem5
RUN CC=gcc-5 CXX=g++-5 scons build/X86/gem5.opt \
    --default=X86 \
    EXTRAS=/opt/gem5-gpu/src:/opt/gpgpu-sim/src:/opt/gpgpu-sim/src/cuda-sim \
    GPGPU_SIM=True -j$(nproc)

# =========================
# Workspace
# =========================
WORKDIR /workspace






