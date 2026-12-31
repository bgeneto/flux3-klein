#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="${1:-http://127.0.0.1:8368}"
key=${API_KEY:-$(sed -n 's/^API_KEY=//p' .env | tr -d "\"'\r ")}
auth=(-H "Authorization: Bearer $key")
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
curl -fsS --retry 30 --retry-delay 1 --retry-all-errors "$base/healthz" 2>/dev/null # may have just started
[[ $(curl -s -o /dev/null -w '%{http_code}' "$base/v1/models") == 401 ]]
curl -fsS "${auth[@]}" "$base/v1/models" | jq -e '.data[] | select(.id=="flux3-klein")'
[[ $(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" "$base/sdcpp/v1/model-files") == 404 ]]
curl -fsS --max-time 3600 "${auth[@]}" -H 'Content-Type: application/json' \
  -d '{"model":"flux3-klein","prompt":"A studio photograph of a small cobalt blue ceramic cup on a pale oak table, soft daylight, realistic materials, editorial product photography, uncluttered background.","size":"512x512","n":1}' \
  "$base/v1/images/generations" > "$out/gen.json"
jq -er '.data[0].b64_json' "$out/gen.json" | base64 -d > generated.png
test -s generated.png
curl -fsS --max-time 3600 "${auth[@]}" -F 'image=@generated.png' \
  -F 'prompt=Change only the cup color to warm orange. Keep its exact shape, lighting, background and composition.' \
  -F 'size=512x512' "$base/v1/images/edits" > "$out/edit.json"
jq -er '.data[0].b64_json' "$out/edit.json" | base64 -d > edited.png
test -s edited.png
curl -fsSN --max-time 3600 "${auth[@]}" -H 'Content-Type: application/json' \
  -d '{"model":"flux3-klein","prompt":"A small cobalt blue ceramic cup","size":"512x512","stream":true,"partial_images":1,"output_format":"webp"}' \
  "$base/v1/images/generations" > "$out/stream.txt"
grep -q '^event: image_generation.partial_image' "$out/stream.txt"
grep -q '^event: image_generation.completed' "$out/stream.txt"
echo "Smoke test OK: generated.png and edited.png"
