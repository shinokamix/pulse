#!/bin/sh
# One-command installer for the `pulse` CLI binary from GitHub Releases.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/shinokamix/pulse/main/install.sh | sh
#   sh install.sh [--repo owner/pulse] [--version v0.2.0] [--dir ~/.local/bin]
set -eu

REPO="${PULSE_REPO:-shinokamix/pulse}"
VERSION="${PULSE_VERSION:-latest}"
BIN_DIR="${PULSE_BIN_DIR:-$HOME/.local/bin}"

require_arg() {
  if [ "$2" -lt 2 ]; then
    echo "error: option $1 requires a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) require_arg "$1" "$#"; REPO="$2"; shift 2 ;;
    --repo=*) REPO="${1#*=}"; shift ;;
    --version) require_arg "$1" "$#"; VERSION="$2"; shift 2 ;;
    --version=*) VERSION="${1#*=}"; shift ;;
    --dir) require_arg "$1" "$#"; BIN_DIR="$2"; shift 2 ;;
    --dir=*) BIN_DIR="${1#*=}"; shift ;;
    -h|--help)
      echo "usage: install.sh [--repo OWNER/REPO] [--version vX.Y.Z|latest] [--dir DIR]"
      exit 0
      ;;
    *) echo "error: unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -n "$REPO" ] || { echo "error: repository must not be empty" >&2; exit 2; }

OS="$(uname -s)"
ARCH="$(uname -m)"
case "${OS}_${ARCH}" in
  Linux_x86_64)  TARGET="linux-x86_64" ;;
  Darwin_arm64)  TARGET="macos-arm64" ;;
  *) echo "error: no prebuilt binary for ${OS} ${ARCH}" >&2; exit 1 ;;
esac

ARCHIVE="pulse-${TARGET}.tar.gz"
if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading ${ARCHIVE} from ${REPO} (${VERSION})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP}/SHA256SUMS.txt"

EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f { print $1 }' "${TMP}/SHA256SUMS.txt")"
[ -n "$EXPECTED" ] || { echo "error: ${ARCHIVE} not found in SHA256SUMS.txt" >&2; exit 1; }

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMP}/${ARCHIVE}" | awk '{ print $1 }')"
else
  ACTUAL="$(shasum -a 256 "${TMP}/${ARCHIVE}" | awk '{ print $1 }')"
fi
[ "$ACTUAL" = "$EXPECTED" ] || { echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2; exit 1; }

tar -xzf "${TMP}/${ARCHIVE}" -C "$TMP" pulse
mkdir -p "$BIN_DIR"
install -m 755 "${TMP}/pulse" "${BIN_DIR}/pulse"
echo "Installed pulse -> ${BIN_DIR}/pulse"

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *) echo "Note: add ${BIN_DIR} to your PATH: export PATH=\"${BIN_DIR}:\$PATH\"" ;;
esac
