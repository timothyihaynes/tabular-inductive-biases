#!/usr/bin/env bash
# Build without the outline boxes and report how long the main text is.
# The limit is 8 pages, not counting references and the appendix.
set -euo pipefail
cd "$(dirname "$0")"
sed 's/^\\showoutlinetrue/\\showoutlinefalse/' main.tex > _pagecheck.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error _pagecheck.tex >/dev/null 2>&1
pages=$(pdfinfo _pagecheck.pdf | awk '/^Pages/{print $2}')
end=""
for p in $(seq 1 "$pages"); do
  if pdftotext -f "$p" -l "$p" _pagecheck.pdf - | grep -qE '^(REFERENCES|References)$'; then end=$p; break; fi
done
if [ -z "$end" ]; then
  echo "No References heading found (no citations yet?). Total pages: $pages"
else
  echo "References start on page $end, so the main text runs to page $end (limit 8)."
fi
latexmk -C _pagecheck.tex >/dev/null 2>&1; rm -f _pagecheck.tex
