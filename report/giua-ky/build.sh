#!/usr/bin/env bash
# Build main.pdf: xelatex -> bibtex -> xelatex x2.
# Dùng xelatex/bibtex trong PATH (TeX Live, MiKTeX); không có thì thử MiKTeX mặc định trên Windows.
set -e
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -vi gcc.exe | paste -sd:)
cd "$(dirname "$0")"
if command -v xelatex >/dev/null 2>&1; then
  XELATEX=$(command -v xelatex)
  BIBTEX=$(command -v bibtex)
else
  BIN="C:/Users/chous/AppData/Local/Programs/MiKTeX/miktex/bin/x64"
  XELATEX="$BIN/xelatex.exe"
  BIBTEX="$BIN/bibtex.exe"
fi
OPTS=(-interaction=nonstopmode)
case "$XELATEX" in *[Mm]ik[Tt]e[Xx]*) OPTS=(--enable-installer "${OPTS[@]}");; esac
"$XELATEX" "${OPTS[@]}" main.tex
"$BIBTEX" main
"$XELATEX" "${OPTS[@]}" main.tex
"$XELATEX" "${OPTS[@]}" main.tex
