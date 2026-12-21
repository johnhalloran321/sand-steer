#!/bin/bash
# Build the SAND overview figures from TikZ: inlines preamble.tex into each <variant>.body.tex,
# compiles with pdflatex, and renders a 300-dpi PNG with Ghostscript.
#   ./build.sh variantA variantB        paper figures: variantA.pdf/.png, variantB.pdf/.png
#   ./build.sh readme                   README figures: sand_overview_light.png, sand_overview_dark.png
#   OUT=/some/dir ./build.sh ...        write all outputs (.tex of the README variants, .pdf, .png) there
# variantB is the paper's Figure 1 (sand_overview.pdf); variantA is an alternative flow layout.
# The README variants are variantB on a rounded background (readme_background.tex); the dark one also
# appends readme_dark.tex. Copy the PNGs to ../../assets/ to update the README.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-.}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

compile() {  # compile() name device: $OUT/name.tex -> $OUT/name.pdf -> $OUT/name.png
  local n=$1 dev=$2
  (cd "$OUT" && pdflatex -interaction=nonstopmode -halt-on-error "$n.tex" > "$n.log" 2>&1) \
    || { grep -A5 '^!' "$OUT/$n.log" | head -30; exit 1; }
  gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=$dev -r300 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
     -sOutputFile="$OUT/$n.png" "$OUT/$n.pdf"
  rm -f "$OUT/$n.aux" "$OUT/$n.log"
}

readme() {  # readme() light|dark: variantB on the background panel, transparent outside the rounded corners
  local theme=$1 bg extra
  if [ "$theme" = dark ]; then bg=221E1A; extra=readme_dark.tex; else bg=F5F0E4; extra=; fi
  python3 -I - "$OUT/sand_overview_$theme.tex" "$bg" $extra <<'PY'
import sys
out, bg, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
p = open('preamble.tex').read() + '\\definecolor{bgc}{HTML}{%s}\n' % bg + open('readme_background.tex').read()
for e in extra:
    p += open(e).read()
b = open('variantB.body.tex').read()
b = b.replace('border=2pt', 'border=0pt').replace('fill=white,inner sep=1.5pt', 'fill=bgc,inner sep=1.5pt')
open(out, 'w').write(b.replace('%%PREAMBLE%%', p))
PY
  compile "sand_overview_$theme" pngalpha
}

for v in "$@"; do
  case "$v" in
    readme) readme light; readme dark ;;
    readme_light) readme light ;;
    readme_dark) readme dark ;;
    *)
      python3 -I -c "import sys;p=open('preamble.tex').read();b=open('$v.body.tex').read();open(sys.argv[1],'w').write(b.replace('%%PREAMBLE%%',p))" "$OUT/$v.tex"
      compile "$v" png16m ;;
  esac
done
