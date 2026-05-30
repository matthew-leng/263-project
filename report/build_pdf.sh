#!/usr/bin/env bash
# Build report/final_report.{tex,pdf} from final_report.md via pandoc + xelatex.
# Run from anywhere: scripts cd to the report/ directory so the ../results/analysis
# figure paths resolve at LaTeX compile time.
set -euo pipefail
cd "$(dirname "$0")"

SRC="final_report.md"
TITLE="Are VLMs Ready to Drive? A Spatial, Temporal, and 3D Evaluation of VLMs on Autonomous-Driving Scenes"
AUTHORS="Allen Wang, Jack He, Liwu Yu, Ziyang Leng"
DATE="University of California, Los Angeles. CS 263 Final Project."

# Body = report minus its first 7 lines (the title/author/course block), which we
# instead pass as document metadata so pandoc emits a proper \maketitle.
BODY="$(mktemp -t advqa).md"
trap 'rm -f "$BODY"' EXIT
tail -n +8 "$SRC" > "$BODY"

pandoc "$BODY" \
  --from=markdown \
  --standalone \
  --shift-heading-level-by=-1 \
  -V documentclass=article \
  -V fontsize=11pt \
  -V geometry:margin=1in \
  -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  -M title="$TITLE" \
  -M author="$AUTHORS" \
  -M date="$DATE" \
  --include-in-header=pandoc-header.tex \
  -o final_report.tex

latexmk -xelatex -interaction=nonstopmode -halt-on-error final_report.tex
latexmk -c >/dev/null 2>&1 || true
echo "Built: report/final_report.tex and report/final_report.pdf"
