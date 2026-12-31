#!/bin/bash
set -euo pipefail
for f in /models/flux3-image-klein-Q8_0.gguf /models/Qwen3VL-4B-Instruct-Q8_0.gguf /models/ae.safetensors; do
  [[ -s "$f" && -r "$f" ]] || { echo "Missing/unreadable: $f - see: docker compose logs init" >&2; exit 1; }
done
[[ ${#API_KEY} -ge 32 ]] || { echo "API_KEY missing or too short" >&2; exit 1; }
(umask 077; printf '%s\n' "$API_KEY" > /tmp/api_key) # sd-server only takes it from a file or argv
mkdir -p /tmp/dgl /tmp/output /tmp/cuda-cache
server=/opt/sd/bin/sd-server
if [[ ! -x "$server" ]]; then
  server=/sd-server
  export LD_LIBRARY_PATH="/sd.cpp/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi
# Docker normally exposes only GPU_ID, which is then CUDA0. WSL2 exposes every GPU
# regardless, so pick it here, numbered as nvidia-smi does.
if [[ $(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') -gt 1 ]]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
fi
# Idle seconds before weights leave VRAM and RAM; the next request reloads them. 0 = never,
# which sd-server spells -1 (its own 0 means "unload after every image").
idle="${IDLE_UNLOAD_SECONDS:-300}"
[[ "$idle" =~ ^(0|[1-9][0-9]{0,6})$ ]] || { echo "IDLE_UNLOAD_SECONDS must be 0 (never) or a number of seconds" >&2; exit 1; }
ttl=$idle; [[ "$idle" == 0 ]] && ttl=-1
args=(--listen-ip 0.0.0.0 --listen-port 8368
  --diffusion-model /models/flux3-image-klein-Q8_0.gguf
  --llm /models/Qwen3VL-4B-Instruct-Q8_0.gguf
  --vae /models/ae.safetensors
  --steps 16 --cfg-scale 1.0 --sampling-method euler
  --attn-type flash --linear-type dit=i8 --disable-image-metadata
  --model-dir /models --dgl-dir /tmp/dgl --output-dir /tmp/output
  --api-key-file /tmp/api_key --no-media-view
  --max-pending-jobs 1 --completed-ttl-seconds 60 --max-generation-pixels "${MAX_PIXELS:-1572864}"
  --weight-residency-ttl "$ttl" --autodl off --eager-load)
# Whole-image VAE decode: tiling shifts colours between tiles. It fits in 12 GB because
# the text encoder waits in RAM (te=cpu) and only visits the GPU to encode a prompt.
case "${VRAM_MODE:-gpu}" in
  gpu) args+=(--auto-fit off --backend diffusion=CUDA0,te=CUDA0,vae=CUDA0 --params-backend te=cpu);;
  auto) args+=(--auto-fit on --vae-tiling --vae-tile-size 512 --vae-tile-overlap 0.25);;
  *) echo "VRAM_MODE must be gpu or auto" >&2; exit 1;;
esac
# Skips some denoising passes by forecasting them: off = every pass, fast = most skipped.
case "${STEP_CACHE:-balanced}" in
  off) ;;
  balanced) args+=(--cache-mode spectrum --cache-option warmup=6);;
  fast) args+=(--cache-mode spectrum);;
  *) echo "STEP_CACHE must be off, balanced or fast" >&2; exit 1;;
esac
exec "$server" "${args[@]}"
