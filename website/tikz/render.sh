#!/usr/bin/env sh
# Compile the versioned TikZ sources into the SVG assets served by the site.
#
# Two other mesh diagrams -- unstructured-mesh-diagram.svg and
# block-structured-mesh-diagram.svg -- are NOT tikz: they are computed
# directly by website/diagrams/generate_mesh_diagrams.py (real grid geometry,
# not hand-drawn beziers). Run that script to regenerate them.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output_dir="$script_dir/../static/img"
temp_dir=$(mktemp -d)
trap 'rm -rf "$temp_dir"' EXIT

for name in tensor-mesh-diagram; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory "$temp_dir" \
    "$script_dir/$name.tex" >/dev/null
  pdftocairo -svg "$temp_dir/$name.pdf" "$output_dir/$name.svg"
done
