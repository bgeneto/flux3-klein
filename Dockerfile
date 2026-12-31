# syntax=docker/dockerfile:1
# Upstream exact linux/amd64 digest from GHCR (FLUX.3 supported).
ARG SD_IMAGE=ghcr.io/leejet/stable-diffusion.cpp:master-cuda@sha256:1432656a02f631bee5b497606f72bf44ffc60dbd53567ccc51277e43603b504f
FROM ${SD_IMAGE} AS donor
USER root
# Preserve backend plugins, resolve their ELF dependencies, omit sd-cli,
# development toolchain and unused CUDA runtime components.
RUN mkdir -p /extract/bin /extract/lib /extract/licenses && \
    cp /sd.cpp/bin/sd-server /extract/bin/ && \
    find /sd.cpp/bin -maxdepth 1 \( -type f -o -type l \) -name '*.so*' -exec cp -P -t /extract/bin {} + && \
    export LD_LIBRARY_PATH="/sd.cpp/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" && \
    for f in /extract/bin/*; do ldd "$f" 2>/dev/null || true; done > /tmp/ldd.txt && \
    awk '/=> \// {print $3} /^\s*\// {print $1}' /tmp/ldd.txt | sort -u | while read -r f; do \
      case "$(basename "$f")" in libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*|ld-linux*|libcuda.so*|libnvidia-ml.so*|libnccl.so*) ;; \
      *) if [ ! -e "/extract/bin/$(basename "$f")" ]; then cp -L "$f" "/extract/lib/$(basename "$f")"; fi;; esac; done && \
    if [ -d /usr/share/licenses ]; then cp -a /usr/share/licenses/. /extract/licenses/; fi && \
    find /sd.cpp/bin -maxdepth 1 -name '*.txt' -exec cp -t /extract/licenses {} + && \
    if [ -f /usr/local/cuda/EULA.txt ]; then cp /usr/local/cuda/EULA.txt /extract/licenses/CUDA-EULA.txt; fi
# NCCL (256 MB) is linked but only called with 2+ GPUs; this service uses one. The stub
# satisfies the loader and reports an error if a multi-GPU path were ever reached.
FROM ubuntu:24.04 AS nccl-stub
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
    { for f in AllReduce CommDestroy CommInitAll CommInitRankConfig GetUniqueId GroupEnd GroupStart; do \
        echo "int nccl$f(void){return 3;}"; done; \
      echo 'const char*ncclGetErrorString(int e){(void)e;return "NCCL removed: single-GPU image";}'; } > /stub.c && \
    gcc -shared -fPIC -O2 -s -Wl,-soname,libnccl.so.2 -o /libnccl.so.2 /stub.c
# Native Ubuntu glibc matches the upstream CUDA Ubuntu 24.04 base.
FROM ubuntu:24.04 AS slim
COPY --from=donor /extract/ /opt/sd/
COPY --from=nccl-stub /libnccl.so.2 /opt/sd/lib/
COPY scripts/start.sh scripts/health.sh /app/
ENV LD_LIBRARY_PATH=/opt/sd/lib:/opt/sd/bin:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/wsl/lib \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN test -x /opt/sd/bin/sd-server && ! ldd /opt/sd/bin/libggml-cuda.so | grep "not found" | grep -v libcuda.so.1
USER 1000:1000
ENTRYPOINT ["/bin/bash","/app/start.sh"]
# Compatibility fallback: original upstream full runtime (no pruning).
FROM ${SD_IMAGE} AS upstream
USER root
COPY scripts/start.sh scripts/health.sh /app/
USER 1000:1000
ENTRYPOINT ["/bin/bash","/app/start.sh"]
