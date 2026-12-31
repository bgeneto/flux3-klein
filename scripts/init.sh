#!/bin/sh
# Runs as root in the one-shot "init" service before everything else: checks the
# API key and, the first time, downloads the weights.
set -eu
umask 022
die() { echo "ERROR: $*" >&2; exit 1; }
owner=$(stat -c %u /init.sh) # whoever cloned the repository keeps ownership of the files

case $API_KEY in *[!A-Za-z0-9._~+/=-]*) bad=1;; *) bad=0;; esac
[ $bad = 0 ] && [ ${#API_KEY} -ge 32 ] ||
  die 'API_KEY in .env needs 32 or more characters, only letters, digits and . _ ~ + / = - (openssl rand -hex 32)'

if [ "$(stat -c %u /models)" = 0 ] && [ -z "$(ls -A /models)" ]; then chown "$owner" /models; fi # just created by Docker
perm=$(stat -c %a /models)
case $perm in *[57]) ;; *) [ "$(stat -c %u /models)" = "$APP_UID" ] || die "MODELS_DIR is private (mode $perm); run: chmod o+rx on it";; esac
auth=/tmp/auth # a header file keeps the token out of the process list
: > "$auth"
if [ -n "${HF_TOKEN:-}" ]; then printf 'Authorization: Bearer %s\n' "$HF_TOKEN" > "$auth"; fi

fetch() {
  repo=$1 name=$2 url="https://huggingface.co/$1/resolve/$3/$2" file="/models/$2"
  [ ! -s "$file" ] || return 0
  # Hugging Face announces the SHA-256 and the size before redirecting to the file.
  head=$(curl -sS --retry 5 --retry-all-errors --retry-max-time 60 -I -H "@$auth" "$url" | tr -d '\r') || die "cannot reach huggingface.co"
  case $(echo "$head" | awk 'NR==1{print $2}') in
    2*|3*) ;;
    401|403) die "no access to $name: accept the terms at https://huggingface.co/$repo and set HF_TOKEN in .env";;
    *) die "Hugging Face answered '$(echo "$head" | head -n1)' for $name";;
  esac
  field() { echo "$head" | awk -v k="$1:" 'tolower($1)==k {gsub(/"/,"",$2); print $2; exit}'; }
  sha=$(field x-linked-etag) size=$(field x-linked-size)
  echo "$sha" | grep -Eqx '[a-f0-9]{64}' || die "no SHA-256 announced for $name; refusing an unverifiable download"
  have=$(stat -c %s "$file.part" 2>/dev/null || echo 0)
  free=$(df -Pk /models | awk 'NR==2{print $4}')
  [ "$free" -gt $(((size - have) / 1024)) ] || die "not enough space in MODELS_DIR for $name ($((size / 1000000)) MB)"
  if [ "$have" -lt "$size" ]; then
    curl -fsSL --retry 10 --retry-delay 3 --retry-all-errors -C - -H "@$auth" -o "$file.part" "$url" &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      echo "downloading $name: $(($(stat -c %s "$file.part" 2>/dev/null || echo 0) / 1000000)) of $((size / 1000000)) MB"
      sleep 5
    done
    wait $pid || die "download of $name interrupted; run docker compose up -d again to resume"
  fi
  echo "verifying $name"
  echo "$sha  $file.part" | sha256sum -c - >/dev/null 2>&1 || { rm -f "$file.part"; die "$name is corrupt; run docker compose up -d again"; }
  chown "$owner" "$file.part"
  mv "$file.part" "$file"
}
# The smallest first: it is the gated one, so a missing token shows at once.
fetch black-forest-labs/flux-3-image-klein ae.safetensors "${VAE_REV:-main}"
fetch Qwen/Qwen3-VL-4B-Instruct-GGUF Qwen3VL-4B-Instruct-Q8_0.gguf "${TE_REV:-main}"
fetch DogukanUrker/FLUX.3-Image-Klein-GGUF flux3-image-klein-Q8_0.gguf "${DIT_REV:-main}"
echo "ready"
