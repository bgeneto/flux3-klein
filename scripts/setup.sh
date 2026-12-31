#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(id -u) == 0 ]]; then echo "Run setup as a non-root user with Docker access." >&2; exit 1; fi
umask 077
[[ -f .env ]] || cp .env.example .env
# A setting as compose sees it: shell first, then .env.
setting() {
  if [[ -n ${!1:-} ]]; then printf '%s' "${!1}"; else sed -n "s/^$1=//p" .env | tail -n1 | sed "s/[[:space:]]#.*//" | tr -d "\"'\r" | sed 's/[[:space:]]*$//'; fi
}
models=$(setting MODELS_DIR); models=${models:-./models}
[[ $models != "~"* ]] || models=$HOME${models#"~"}
if [[ ! -e $models ]]; then
  mkdir -p "$models" || { echo "Cannot create MODELS_DIR=$models: create it and give this user write access." >&2; exit 1; }
  chmod 755 "$models"
fi
mkdir -p secrets
# Docker creates missing mount sources as root-owned directories.
if [[ -d secrets/api_key || ! -w $models || ! -w secrets ]]; then
  echo "$models or secrets/ is not usable by this user (was the stack started before setup?). Fix it, then rerun setup:" >&2
  [[ ! -d secrets/api_key ]] || echo '  sudo rmdir secrets/api_key' >&2
  [[ -w secrets ]] || echo "  sudo chown $(id -u):$(id -g) secrets" >&2
  [[ -w $models ]] || echo "  sudo chown $(id -u):$(id -g) '$models'" >&2
  exit 1
fi
echo "Weights go to: $(cd "$models" && pwd)"
# The containers must run as the owner of secrets/api_key (0600), also with an .env made by hand.
for v in "APP_UID=$(id -u)" "APP_GID=$(id -g)"; do
  if grep -q "^${v%%=*}=" .env; then sed -i "s/^${v%%=*}=.*/$v/" .env; else echo "$v" >> .env; fi
done
# API_KEY from .env only: clients often export the same name for other services.
key=$(unset API_KEY; setting API_KEY)
if [[ -n $key ]]; then
  [[ $key =~ ^[A-Za-z0-9._~+/=-]{32,256}$ ]] || { echo 'API_KEY must have 32 to 256 characters: letters, digits and . _ ~ + / = -' >&2; exit 1; }
  printf '%s\n' "$key" > secrets/api_key
elif [[ ! -s secrets/api_key ]]; then
  openssl rand -hex 32 > secrets/api_key
fi
chmod 600 secrets/api_key
echo 'Review model terms before fetching: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md'
[[ ${ACCEPT_MODEL_LICENSE:-} == yes ]] || { echo 'Set ACCEPT_MODEL_LICENSE=yes after reviewing the terms.'; exit 1; }
# Shell variable first, then HF_TOKEN= in .env. A header file keeps it out of the process list.
HF_TOKEN=$(setting HF_TOKEN)
auth=()
if [[ -n $HF_TOKEN ]]; then
  header=$(mktemp); trap 'rm -f "$header"' EXIT
  printf 'Authorization: Bearer %s\n' "$HF_TOKEN" > "$header"
  auth=(-H "@$header")
fi
# The VAE is gated: find out before downloading 10 GB of the other weights.
if [[ ! -s $models/ae.safetensors ]] && ! curl -fsS -o /dev/null -I "${auth[@]}" "https://huggingface.co/black-forest-labs/flux-3-image-klein/resolve/${VAE_REV:-main}/ae.safetensors"; then
  echo 'No access to ae.safetensors: accept the terms on the model page and set HF_TOKEN in .env.' >&2; exit 1
fi
download() {
  local repo="$1" name="$2" rev="$3" target="$models/$2"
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
  printf '%s  %s\n' "$sha" "$name" >> "$models/SHA256SUMS"
}
download DogukanUrker/FLUX.3-Image-Klein-GGUF flux3-image-klein-Q8_0.gguf "${DIT_REV:-main}"
download Qwen/Qwen3-VL-4B-Instruct-GGUF Qwen3VL-4B-Instruct-Q8_0.gguf "${TE_REV:-main}"
download black-forest-labs/flux-3-image-klein ae.safetensors "${VAE_REV:-main}"
# Only our own files: the directory may be shared. Older manifests have a models/ prefix.
ours='(flux3-image-klein-Q8_0\.gguf|Qwen3VL-4B-Instruct-Q8_0\.gguf|ae\.safetensors)$'
if [[ -s $models/SHA256SUMS ]] && sums=$(sed 's#  models/#  #' "$models/SHA256SUMS" | grep -E "  $ours"); then
  (cd "$models" && sha256sum -c - <<<"$sums")
fi
echo "Ready. Run docker compose up -d --build"
