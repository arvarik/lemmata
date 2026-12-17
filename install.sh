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
  log_info "Target: ${TARGET}"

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

  TARBALL="${BINARY_NAME}-${TARGET}.tar.gz"
  CHECKSUM_FILE="${BINARY_NAME}-${TARGET}.sha256"

  TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t 'lemmata-install')"
  trap cleanup EXIT
  trap 'exit 1' HUP INT TERM

  # 4. Download the archive and its checksum.
  log_info "Downloading ${DOWNLOAD_BASE}/${TARBALL}..."
  if ! download_file "${DOWNLOAD_BASE}/${TARBALL}" "${TMP_DIR}/${TARBALL}"; then
    log_error "Download failed: ${DOWNLOAD_BASE}/${TARBALL}"
    exit 1
  fi

  # 5. Verify the SHA-256 checksum. A missing checksum or hash tool is an error unless the caller opts out.
  if ! download_file "${DOWNLOAD_BASE}/${CHECKSUM_FILE}" "${TMP_DIR}/${CHECKSUM_FILE}"; then
    insecure_or_fail "Could not download ${CHECKSUM_FILE}"
  else
    ACTUAL_HASH="$(sha256_of "${TMP_DIR}/${TARBALL}")"
    if [ -z "$ACTUAL_HASH" ]; then
      insecure_or_fail "No SHA-256 tool found (sha256sum, shasum, or openssl)"
    else
      EXPECTED_HASH="$(head -n 1 "${TMP_DIR}/${CHECKSUM_FILE}" | cut -d ' ' -f 1)"
      if [ "$EXPECTED_HASH" != "$ACTUAL_HASH" ]; then
        log_error "Checksum verification failed for ${TARBALL}."
        printf "  Expected: %s\n" "$EXPECTED_HASH" >&2
        printf "  Actual:   %s\n" "$ACTUAL_HASH" >&2
        exit 1
      fi
      log_info "Checksum verified (${ACTUAL_HASH})"
    fi
  fi

  # 6. Unpack the binary.
  log_info "Extracting archive..."
  tar -xzf "${TMP_DIR}/${TARBALL}" -C "${TMP_DIR}"
  UNPACKED_BIN="${TMP_DIR}/${BINARY_NAME}"
  if [ ! -f "$UNPACKED_BIN" ]; then
    log_error "Could not find '${BINARY_NAME}' in the downloaded archive."
    exit 1
  fi

  # 7. Install atomically: copy next to the destination, check it runs, then rename over the old binary.
  #    A rename never writes into a running executable, so upgrading in place cannot hit ETXTBSY.
  DEST_PATH="${DEST_DIR}/${BINARY_NAME}"
  TMP_DEST="$(mktemp "${DEST_DIR}/.${BINARY_NAME}.XXXXXX")"
  cp "$UNPACKED_BIN" "$TMP_DEST"
  chmod 755 "$TMP_DEST"
  if ! INSTALLED_VERSION="$("$TMP_DEST" --version 2>&1)"; then
    if [ -n "${LEMMATA_TARGET:-}" ]; then
      log_warn "The ${TARGET} binary does not run on this host; installing it anyway because LEMMATA_TARGET is set."
      INSTALLED_VERSION=""
    else
      log_error "The downloaded binary does not run on this host: ${INSTALLED_VERSION}"
      exit 1
    fi
  fi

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
