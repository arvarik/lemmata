#!/bin/sh
# Lemmata CLI standalone installer
# Repository: https://github.com/arvarik/lemmata
#
#   curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh
#
# Environment overrides:
#   VERSION                 Release tag to install, e.g. v0.1.1 (default: the latest release)
#   BIN_DIR                 Install directory (default: /usr/local/bin when writable, else ~/.local/bin)
#   LEMMATA_TARGET          Target triple to download (default: detected; Linux gets the static musl build)
#   LEMMATA_CUDA            auto (default): on x86_64 Linux with an NVIDIA driver 560+ and the CUDA 12
#                           runtime, install the CUDA 12 build, else the musl build. 1: require it. 0: never.
#   LEMMATA_DOWNLOAD_BASE   URL that holds the release assets (default: the GitHub release of VERSION)
#
# Options (pass with `sh -s -- <option>` when piping):
#   --allow-insecure-no-checksum   Install even when no SHA-256 tool or checksum file is available
#
# Everything runs from main() on the last line, so a download cut short runs nothing.

set -eu

REPO="arvarik/lemmata"
BINARY_NAME="lemmata"

log_info() {
  printf "%s==>%s %s%s%s\n" "$GREEN" "$RESET" "$BOLD" "$1" "$RESET"
}

log_warn() {
  printf "%sWarning:%s %s\n" "$YELLOW" "$RESET" "$1" >&2
}

log_error() {
  printf "%sError:%s %s\n" "$RED" "$RESET" "$1" >&2
}

download_file() {
  if [ "$DOWNLOADER" = "curl" ]; then
    curl -fsSL --retry 3 "$1" -o "$2"
  else
    wget -qO "$2" "$1"
  fi
}

# Print the latest release tag: the /releases/latest redirect first, then the GitHub API.
resolve_latest_tag() {
  if [ "$DOWNLOADER" = "curl" ]; then
    _url="$(curl -fsSLI --retry 3 -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)"
  else
    _url="$(wget -S --spider --max-redirect=0 "https://github.com/${REPO}/releases/latest" 2>&1 | awk 'tolower($1) == "location:" { print $2 }' | tail -n 1 | tr -d '\r' || true)"
  fi
  _tag="${_url##*/}"
  case "$_tag" in
    v[0-9]*)
      printf '%s\n' "$_tag"
      return 0
      ;;
  esac
  if [ "$DOWNLOADER" = "curl" ]; then
    _json="$(curl -fsSL --retry 3 -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null || true)"
  else
    _json="$(wget -qO - "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null || true)"
  fi
  printf '%s\n' "$_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\(v[0-9][^"]*\)".*/\1/p' | head -n 1
}

# Print the SHA-256 of a file, or nothing when no hash tool is installed.
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1"
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 -r "$1"
  fi | cut -d ' ' -f 1
}

insecure_or_fail() {
  if [ "$ALLOW_INSECURE" -eq 1 ]; then
    log_warn "$1; installing without checksum verification (--allow-insecure-no-checksum)."
  else
    log_error "$1. Re-run with --allow-insecure-no-checksum to install anyway."
    exit 1
  fi
}

# True on an NVIDIA host that can run the CUDA 12 build: a driver new enough for CUDA 12.6 PTX
# (560 or newer) and the CUDA 12 runtime libraries.
cuda_host() {
  CUDA_SKIP=""
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  _driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
  if [ -z "$_driver" ]; then
    CUDA_SKIP="nvidia-smi sees no GPU"
    return 1
  fi
  if ! [ "${_driver%%.*}" -ge 560 ] 2>/dev/null; then
    CUDA_SKIP="the NVIDIA driver ${_driver} is too old; the CUDA 12 build needs 560 or newer"
    return 1
  fi
  if { ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null; } | grep -q 'libcudart\.so\.12'; then
    return 0
  fi
  for _lib in /usr/local/cuda/lib64/libcudart.so.12 /usr/local/cuda-12*/lib64/libcudart.so.12; do
    [ -e "$_lib" ] && return 0
  done
  CUDA_SKIP="there is no CUDA 12 runtime (libcudart.so.12); install the CUDA 12 libraries (such as the cuda-libraries-12-6 package) or use a Deep Learning AMI"
  return 1
}

# Download the build for $1, verify its checksum, and stage its binary next to the destination.
# Returns 1, with STAGE_FAILED set to `download` or `run`, when the build cannot be downloaded or
# does not run here. A wrong checksum exits. Callers test it with `if`, which turns off `set -e`
# inside, so every step checks its own result.
stage_build() {
  _tarball="${BINARY_NAME}-$1.tar.gz"
  _sums="${BINARY_NAME}-$1.sha256"
  STAGE_FAILED=""
  log_info "Downloading ${DOWNLOAD_BASE}/${_tarball}..."
  if ! download_file "${DOWNLOAD_BASE}/${_tarball}" "${TMP_DIR}/${_tarball}"; then
    STAGE_FAILED="download"
    return 1
  fi

  # A missing checksum or hash tool is an error unless the caller opts out.
  if ! download_file "${DOWNLOAD_BASE}/${_sums}" "${TMP_DIR}/${_sums}"; then
    insecure_or_fail "Could not download ${_sums}"
  else
    _actual="$(sha256_of "${TMP_DIR}/${_tarball}")"
    if [ -z "$_actual" ]; then
      insecure_or_fail "No SHA-256 tool found (sha256sum, shasum, or openssl)"
    else
      _expected="$(head -n 1 "${TMP_DIR}/${_sums}" | cut -d ' ' -f 1)"
      if [ "$_expected" != "$_actual" ]; then
        log_error "Checksum verification failed for ${_tarball}."
        printf "  Expected: %s\n" "$_expected" >&2
        printf "  Actual:   %s\n" "$_actual" >&2
        exit 1
      fi
      log_info "Checksum verified (${_actual})"
    fi
  fi

  log_info "Extracting archive..."
  rm -rf "${TMP_DIR}/unpack"
  if ! mkdir "${TMP_DIR}/unpack" || ! tar -xzf "${TMP_DIR}/${_tarball}" -C "${TMP_DIR}/unpack"; then
    log_error "Could not extract ${_tarball}."
    exit 1
  fi
  if [ ! -f "${TMP_DIR}/unpack/${BINARY_NAME}" ]; then
    log_error "Could not find '${BINARY_NAME}' in ${_tarball}."
    exit 1
  fi
  if [ -z "$TMP_DEST" ] && ! TMP_DEST="$(mktemp "${DEST_DIR}/.${BINARY_NAME}.XXXXXX")"; then
    log_error "Cannot create a temporary file in ${DEST_DIR}."
    exit 1
  fi
  if ! cp "${TMP_DIR}/unpack/${BINARY_NAME}" "$TMP_DEST" || ! chmod 755 "$TMP_DEST"; then
    log_error "Cannot write ${TMP_DEST}."
    exit 1
  fi
  if ! INSTALLED_VERSION="$("$TMP_DEST" --version 2>&1)"; then
    STAGE_FAILED="run"
    return 1
  fi
  return 0
}

cleanup() {
  rm -rf "$TMP_DIR"
  if [ -n "$TMP_DEST" ]; then
    rm -f "$TMP_DEST"
  fi
}

main() {
  ALLOW_INSECURE=0
  TMP_DIR=""
  TMP_DEST=""

  if [ -t 1 ]; then
    BOLD="$(printf '\033[1m')"
    GREEN="$(printf '\033[32m')"
    YELLOW="$(printf '\033[33m')"
    RED="$(printf '\033[31m')"
    RESET="$(printf '\033[0m')"
  else
    BOLD=""
    GREEN=""
    YELLOW=""
    RED=""
    RESET=""
  fi

  for arg in "$@"; do
    case "$arg" in
      --allow-insecure-no-checksum) ALLOW_INSECURE=1 ;;
      *)
        log_error "Unknown option: $arg"
        exit 1
        ;;
    esac
  done

  # 1. Detect the platform. Linux gets the static musl build, which runs on any glibc or musl distro.
  OS="$(uname -s)"
  case "$OS" in
    Linux*) OS_TARGET="unknown-linux-musl" ;;
    Darwin*) OS_TARGET="apple-darwin" ;;
    *)
      log_error "Unsupported operating system: $OS"
      exit 1
      ;;
  esac

  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64 | amd64) ARCH_TARGET="x86_64" ;;
    aarch64 | arm64) ARCH_TARGET="aarch64" ;;
    *)
      log_error "Unsupported CPU architecture: $ARCH"
      exit 1
      ;;
  esac

  TARGET="${LEMMATA_TARGET:-${ARCH_TARGET}-${OS_TARGET}}"

  # The CUDA 12 build exists for x86_64 Linux. An explicit LEMMATA_TARGET wins over detection.
  CUDA_MODE="${LEMMATA_CUDA:-auto}"
  case "$CUDA_MODE" in
    0 | 1 | auto) ;;
    *)
      log_error "LEMMATA_CUDA must be 0, 1, or auto (got '${CUDA_MODE}')."
      exit 1
      ;;
  esac
  CUDA_TARGET="x86_64-unknown-linux-gnu-cuda12"
  TRY_CUDA=0
  if [ -z "${LEMMATA_TARGET:-}" ] && [ "$TARGET" = "x86_64-unknown-linux-musl" ]; then
    if [ "$CUDA_MODE" = 1 ]; then
      TRY_CUDA=1
      CUDA_WHY="LEMMATA_CUDA=1"
    elif [ "$CUDA_MODE" = auto ]; then
      if cuda_host; then
        TRY_CUDA=1
        CUDA_WHY="NVIDIA GPU found"
      elif [ -n "$CUDA_SKIP" ]; then
        log_warn "Not installing the CUDA 12 build: ${CUDA_SKIP}."
      fi
    fi
  elif [ "$CUDA_MODE" = 1 ]; then
    if [ -n "${LEMMATA_TARGET:-}" ]; then
      log_error "LEMMATA_CUDA=1 does not combine with LEMMATA_TARGET. To force the CUDA build, set LEMMATA_TARGET=x86_64-unknown-linux-gnu-cuda12 alone."
    else
      log_error "The CUDA 12 build is for x86_64 Linux; this machine is ${TARGET}."
    fi
    exit 1
  fi
  if [ "$TRY_CUDA" -eq 1 ]; then
    log_info "Target: ${CUDA_TARGET} (${CUDA_WHY}), else ${TARGET}"
  else
    log_info "Target: ${TARGET}"
  fi

  # 2. Choose the install directory first, so an unwritable one fails before any download.
  if [ -n "${BIN_DIR:-}" ]; then
    DEST_DIR="$BIN_DIR"
  elif [ -w "/usr/local/bin" ] || [ "$(id -u)" -eq 0 ]; then
    DEST_DIR="/usr/local/bin"
  elif [ -n "${HOME:-}" ]; then
    DEST_DIR="${HOME}/.local/bin"
  else
    log_error "HOME is not set. Set BIN_DIR to the directory to install into."
    exit 1
  fi
  if ! mkdir -p "$DEST_DIR" 2>/dev/null || [ ! -w "$DEST_DIR" ]; then
    log_error "Cannot write to ${DEST_DIR}. Re-run with sudo, or set BIN_DIR to a directory you own."
    exit 1
  fi

  if command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
  elif command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
  else
    log_error "Neither curl nor wget found. Please install one to continue."
    exit 1
  fi

  # 3. Resolve where the assets live.
  if [ -n "${LEMMATA_DOWNLOAD_BASE:-}" ]; then
    DOWNLOAD_BASE="${LEMMATA_DOWNLOAD_BASE%/}"
  else
    if [ -z "${VERSION:-}" ]; then
      log_info "Resolving the latest release tag from GitHub..."
      VERSION="$(resolve_latest_tag)"
      if [ -z "$VERSION" ]; then
        log_error "Failed to resolve the latest release tag for ${REPO}. Set VERSION=vX.Y.Z to pin one."
        exit 1
      fi
    fi
    case "$VERSION" in
      v*) TAG="$VERSION" ;;
      *) TAG="v${VERSION}" ;;
    esac
    DOWNLOAD_BASE="https://github.com/${REPO}/releases/download/${TAG}"
  fi

  TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t 'lemmata-install')"
  trap cleanup EXIT
  trap 'exit 1' HUP INT TERM

  # 4. Download, verify, and stage the build next to the destination; check that it runs.
  #    The CUDA build falls back to the musl build when it is missing or does not run.
  INSTALLED_VERSION=""
  if [ "$TRY_CUDA" -eq 1 ]; then
    if stage_build "$CUDA_TARGET"; then
      TARGET="$CUDA_TARGET"
      TRY_CUDA=2
    else
      if [ "$STAGE_FAILED" = "run" ]; then
        REASON="The CUDA 12 build does not run here (${INSTALLED_VERSION}). It needs the CUDA 12 libraries on the loader path, such as LD_LIBRARY_PATH=/usr/local/cuda/lib64."
      else
        REASON="Could not download the CUDA 12 build."
      fi
      if [ "$CUDA_MODE" = 1 ]; then
        log_error "$REASON"
        exit 1
      fi
      log_warn "$REASON Installing the musl build."
      INSTALLED_VERSION=""
    fi
  fi
  if [ "$TRY_CUDA" -ne 2 ] && ! stage_build "$TARGET"; then
    if [ "$STAGE_FAILED" = "download" ]; then
      log_error "Download failed: ${DOWNLOAD_BASE}/${BINARY_NAME}-${TARGET}.tar.gz"
      exit 1
    elif [ -n "${LEMMATA_TARGET:-}" ]; then
      log_warn "The ${TARGET} binary does not run on this host; installing it anyway because LEMMATA_TARGET is set."
      INSTALLED_VERSION=""
    else
      log_error "The downloaded binary does not run on this host: ${INSTALLED_VERSION}"
      exit 1
    fi
  fi

  # 5. Install atomically: rename the staged binary over the old one. A rename never writes into
  #    a running executable, so upgrading in place cannot hit ETXTBSY.
  DEST_PATH="${DEST_DIR}/${BINARY_NAME}"
  log_info "Installing ${BINARY_NAME} to ${DEST_PATH}..."
  mv -f "$TMP_DEST" "$DEST_PATH"
  TMP_DEST=""

  log_info "${BINARY_NAME} installed successfully!"
  if [ -n "$INSTALLED_VERSION" ]; then
    printf "%s\n" "$INSTALLED_VERSION"
  fi

  case ":${PATH}:" in
    *:"${DEST_DIR}":*) ;;
    *)
      log_warn "'${DEST_DIR}' is not in your PATH."
      printf "Add it to your shell configuration file:\n"
      printf "  export PATH=\"%s:\$PATH\"\n\n" "$DEST_DIR"
      ;;
  esac

  log_info "Run '${BINARY_NAME} --help' to get started."
}

main "$@"
