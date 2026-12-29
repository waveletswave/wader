#!/usr/bin/env bash
# Build EF5 from chrimerss/EF5 at a pinned commit.
#
# Usage: scripts/build_ef5.sh [PREFIX]
#
#   PREFIX defaults to ${WADER_CACHE:-$HOME/.cache/wader}/ef5/<commit[:7]>.
#   The executable is installed as PREFIX/bin/ef5; its path is printed as the
#   last line of stdout. If it already exists, nothing is rebuilt. The source
#   and the objects stay in PREFIX/src: the tests link some of them.
#
# EF5 needs a C++ compiler, autoconf, automake, and the headers of libtiff,
# libgeotiff and zlib. On Debian and Ubuntu:
#
#   sudo apt-get install autoconf automake libtiff-dev libgeotiff-dev zlib1g-dev
#
# On a runner of GitHub Actions this script installs them itself.
set -euo pipefail

EF5_REPO="${EF5_REPO:-https://github.com/chrimerss/EF5.git}"
EF5_COMMIT="${EF5_COMMIT:-ac5b5132d1997829ff1f097731219da8991e83af}"
PREFIX="${1:-${WADER_CACHE:-$HOME/.cache/wader}/ef5/${EF5_COMMIT:0:7}}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"
PACKAGES=(autoconf automake libtiff-dev libgeotiff-dev zlib1g-dev)

if [[ -x "$PREFIX/bin/ef5" ]]; then
  echo "EF5 already built at $PREFIX/bin/ef5" >&2
  echo "$PREFIX/bin/ef5"
  exit 0
fi

if [[ "${GITHUB_ACTIONS:-}" == "true" ]] && command -v apt-get >/dev/null; then
  missing=()
  for package in "${PACKAGES[@]}"; do
    dpkg -s "$package" >/dev/null 2>&1 || missing+=("$package")
  done
  if (( ${#missing[@]} )); then
    echo "Installing ${missing[*]} ..." >&2
    sudo apt-get update -qq >&2
    sudo apt-get install -y -qq --no-install-recommends "${missing[@]}" >&2
  fi
fi

src="$PREFIX/src"
rm -rf "$src"
mkdir -p "$src"

echo "Fetching EF5 source at $EF5_COMMIT ..." >&2
git -C "$src" init -q
git -C "$src" remote add origin "$EF5_REPO"
git -C "$src" fetch -q --depth 1 origin "$EF5_COMMIT"
git -C "$src" checkout -q --detach FETCH_HEAD
test "$(git -C "$src" rev-parse HEAD)" = "$EF5_COMMIT"

echo "Building (log: $PREFIX/build.log) ..." >&2
if ! (cd "$src" && autoreconf --force --install && ./configure && make -j "$JOBS") \
     > "$PREFIX/build.log" 2>&1; then
  tail -n 60 "$PREFIX/build.log" >&2
  echo "EF5 build failed. It needs ${PACKAGES[*]}, by their names on Debian and Ubuntu." >&2
  exit 1
fi

mkdir -p "$PREFIX/bin"
cp "$src/bin/ef5" "$PREFIX/bin/ef5"
echo "$PREFIX/bin/ef5"
