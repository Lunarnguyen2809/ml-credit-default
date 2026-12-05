#!/usr/bin/env bash
# Build main.pdf: xelatex -> bibtex -> xelatex x2 (MiKTeX, Windows).
set -e
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -vi gcc.exe | paste -sd:)
cd "$(dirname "$0")"
BIN="C:/Users/chous/AppData/Local/Programs/MiKTeX/miktex/bin/x64"
"$BIN/xelatex.exe" --enable-installer -interaction=nonstopmode main.tex
"$BIN/bibtex.exe" main
"$BIN/xelatex.exe" --enable-installer -interaction=nonstopmode main.tex
"$BIN/xelatex.exe" --enable-installer -interaction=nonstopmode main.tex
