#!/bin/sh
# Builds target/release/lemmata with CUDA in NVIDIA's CUDA 12.6 toolkit image (Ubuntu 22.04),
# then checks what the binary links. Run from the repository root on a host with Docker.
#
# The binary loads the host's CUDA 12 libraries at run time. Its kernels are PTX for compute
# capability 7.5, which the driver compiles for the GPU at hand: T4, A10G, L4, L40S, A100, H100,
# and newer. CUDA 12.6 PTX needs NVIDIA driver 560 or newer.
#
# Optional PR-CI speed overrides (left unset in release.yml so releases keep full fat LTO):
#   CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
set -eu

cargo_reg="${CARGO_HOME:-$HOME/.cargo}/registry"
mkdir -p "$cargo_reg"

set --
if [ -n "${CARGO_PROFILE_RELEASE_LTO:-}" ]; then
  set -- "$@" -e "CARGO_PROFILE_RELEASE_LTO=$CARGO_PROFILE_RELEASE_LTO"
fi
if [ -n "${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-}" ]; then
  set -- "$@" -e "CARGO_PROFILE_RELEASE_CODEGEN_UNITS=$CARGO_PROFILE_RELEASE_CODEGEN_UNITS"
fi

# shellcheck disable=SC2016
docker run --rm -v "$PWD":/src -v "$cargo_reg":/root/.cargo/registry -w /src \
  -e CUDA_COMPUTE_CAP=75 -e HOST_IDS="$(id -u):$(id -g)" "$@" \
  nvidia/cuda:12.6.3-devel-ubuntu22.04 bash -euc '
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends ca-certificates curl gcc g++ pkg-config >/dev/null
    curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.101.0
    . "$HOME/.cargo/env"
    RUSTFLAGS="--cfg lemmata_cuda" cargo build --release --locked
    # The runner has no NVIDIA driver. The toolkit stub stands in for libcuda.so.1, so the binary
    # loads every library it needs and prints its version.
    mkdir -p /tmp/stub && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/stub/libcuda.so.1
    LD_LIBRARY_PATH=/tmp/stub:/usr/local/cuda/lib64 target/release/lemmata --version
    # With CUDA compiled in, `--device cuda` reaches the driver (the stub has no GPU).
    device=$(LD_LIBRARY_PATH=/tmp/stub:/usr/local/cuda/lib64 target/release/lemmata --device cuda models list --json | grep "\"device\"")
    echo "$device"
    case "$device" in *"no CUDA support"*) echo "::error::the build has no CUDA support"; exit 1 ;; esac
    chown -R "$HOST_IDS" target /root/.cargo/registry
  '

bin=target/release/lemmata
# Only glibc, the C++ runtime, and the CUDA 12 libraries that NVIDIA's CUDA 12 runtime installs.
allowed="libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 libgcc_s.so.1 libstdc++.so.6 ld-linux-x86-64.so.2 libcuda.so.1 libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcurand.so.10 libnvrtc.so.12"
for lib in $(readelf -d "$bin" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
  case " $allowed " in
    *" $lib "*) echo "links $lib" ;;
    *) echo "::error::$bin links $lib, which an NVIDIA host may not have"; exit 1 ;;
  esac
done

# Amazon Linux 2023 has glibc 2.34 and GCC 11's libstdc++ (GLIBCXX_3.4.29).
newest() { readelf -V "$bin" | grep -o "$1[0-9.]*" | sed "s/$1//" | sort -uV | tail -n 1; }
check() {
  echo "Newest $1 symbol version: $2"
  if [ -n "$2" ] && [ "$(printf '%s\n' "$2" "$3" | sort -V | tail -n 1)" != "$3" ]; then
    echo "::error::$bin needs $1 $2; Amazon Linux 2023 has $3"
    exit 1
  fi
}
glibc=$(newest GLIBC_)
# A binary that links glibc always has GLIBC_ versions: none means readelf read nothing.
[ -n "$glibc" ] || { echo "::error::readelf found no GLIBC_ symbol versions in $bin"; exit 1; }
check GLIBC_ "$glibc" 2.34
# Empty when the binary does not link libstdc++.
check GLIBCXX_ "$(newest GLIBCXX_)" 3.4.29
