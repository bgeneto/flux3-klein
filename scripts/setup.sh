#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p models secrets
chmod 755 models
if [[ ! -f .env ]]; then
  cp .env.example .env
  sed -i "s/^APP_UID=.*/APP_UID=$(id -u)/;s/^APP_GID=.*/APP_GID=$(id -g)/" .env
fi
if [[ $(id -u) == 0 ]]; then echo "Run setup as a non-root user with Docker access." >&2; exit 1; fi
if [[ ! -s secrets/api_key ]]; then
  openssl rand -hex 32 > secrets/api_key
fi
chmod 600 secrets/api_key
echo 'Review model terms before fetching: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md'
[[ ${ACCEPT_MODEL_LICENSE:-} == yes ]] || { echo 'Set ACCEPT_MODEL_LICENSE=yes after reviewing the terms.'; exit 1; }
# Shell variable first, then HF_TOKEN= in .env. A header file keeps it out of the process list.
if [[ -z ${HF_TOKEN:-} ]]; then HF_TOKEN=$(sed -n 's/^HF_TOKEN=//p' .env | tail -n1 | tr -d "\"'\r "); fi
auth=()
if [[ -n $HF_TOKEN ]]; then
  header=$(mktemp); trap 'rm -f "$header"' EXIT
  printf 'Authorization: Bearer %s\n' "$HF_TOKEN" > "$header"
  auth=(-H "@$header")
fi
# The VAE is gated: find out before downloading 10 GB of the other weights.
if [[ ! -s models/ae.safetensors ]] && ! curl -fsS -o /dev/null -I "${auth[@]}" "https://huggingface.co/black-forest-labs/flux-3-image-klein/resolve/${VAE_REV:-main}/ae.safetensors"; then
  echo 'No access to ae.safetensors: accept the terms on the model page and set HF_TOKEN in .env.' >&2; exit 1
fi
download() {
  local repo="$1" name="$2" rev="$3" target="models/$2"
  local url="https://huggingface.co/$repo/resolve/$rev/$name"
  if [[ -s "$target" ]]; then echo "Already present: $target (not re-downloaded)"; return; fi
  # Obtain HF's LFS SHA256 from the canonical resolve HEAD (before redirects).
  local headers sha
  headers=$(curl -fsS --retry 3 -I "${auth[@]}" "$url")
  sha=$(printf '%s\n' "$headers" | awk 'tolower($1)=="x-linked-etag:" {gsub(/["\r]/,"",$2);print $2}' | tail -n1)
  if [[ ! "$sha" =~ ^[a-fA-F0-9]{64}$ ]]; then
    echo "No Hugging Face SHA256 received for $name; refusing unverified download." >&2; exit 1
  fi
  curl -fL --retry 3 --retry-delay 2 --continue-at - "${auth[@]}" "$url" -o "$target.part"
  if ! printf '%s  %s\n' "$sha" "$target.part" | sha256sum -c -; then
    echo "Checksum mismatch. Remove $target.part before retrying." >&2; exit 1
  fi
  mv "$target.part" "$target"
  chmod 644 "$target"
  printf '%s  %s\n' "$sha" "$target" >> models/SHA256SUMS
}
download DogukanUrker/FLUX.3-Image-Klein-GGUF flux3-image-klein-Q8_0.gguf "${DIT_REV:-main}"
download Qwen/Qwen3-VL-4B-Instruct-GGUF Qwen3VL-4B-Instruct-Q8_0.gguf "${TE_REV:-main}"
download black-forest-labs/flux-3-image-klein ae.safetensors "${VAE_REV:-main}"
if [[ -s models/SHA256SUMS ]]; then sha256sum -c models/SHA256SUMS; fi
echo "Ready. Run docker compose up -d --build"
