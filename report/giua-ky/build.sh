#!/usr/bin/env bash
# Build main.pdf: xelatex -> bibtex -> xelatex x2.
# Dùng xelatex/bibtex trong PATH (TeX Live, MiKTeX); nếu không có thì dùng thư mục MiKTeX trong biến môi trường MIKTEX_BIN.
set -e
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -vi gcc.exe | paste -sd:)
cd "$(dirname "$0")"
if command -v xelatex >/dev/null 2>&1; then
  XELATEX=$(command -v xelatex)
  BIBTEX=$(command -v bibtex)
else
  BIN="${MIKTEX_BIN:-}"
  [ -n "$BIN" ] || { echo "Không tìm thấy xelatex trong PATH; đặt MIKTEX_BIN (thư mục chứa xelatex.exe)." >&2; exit 1; }
  XELATEX="$BIN/xelatex.exe"
  BIBTEX="$BIN/bibtex.exe"
fi
OPTS=(-interaction=nonstopmode)
case "$XELATEX" in *[Mm]ik[Tt]e[Xx]*) OPTS=(--enable-installer "${OPTS[@]}");; esac
"$XELATEX" "${OPTS[@]}" main.tex
"$BIBTEX" main
"$XELATEX" "${OPTS[@]}" main.tex
"$XELATEX" "${OPTS[@]}" main.tex
