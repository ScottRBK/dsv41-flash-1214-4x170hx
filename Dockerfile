# DeepSeek-V4.1-Flash-1214 optimized sm_80 (4x CMP 170HX) image
# Builds all custom CUDA/C++ kernels from source on top of the public
# Morrowmake vllm-cmp170hx base image (CPU-only build; no GPUs required).
ARG BASE_IMAGE=ghcr.io/morrowmake/vllm-cmp170hx@sha256:73e79648b5e2a32633885c65ea2e4a83ffcd7f543899ffb890eeef7edbac709d
FROM ${BASE_IMAGE}

ARG MAX_JOBS=4
ARG FETCH_DENSE_R5=1
ARG UPSTREAM_PREBUILT_COMMIT=be8244d8789e5d20080774026c307585e9e527f6
ARG DENSE_R5_SHA256=c016e0838d1d6af66dd05f247d66fc7d4f9eeea21b20a411c4e07cab907ddea4
ARG FITQ_I512_SHA256=8e544c9a5263b072cb8b92f250871474f08cb32aacc5c0ccb61fb92bbfc37c4f
ARG FITQ_I640_SHA256=16de9d8018addcb8b91bed443223e0e49c3c677bbce2af7b869a23be5e60f1e9

ENV PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}"

# 1. Overlay modified/added vllm_sm80 plugin sources + launcher scripts
COPY overlay/plugin/ /opt/assembly/plugin/
COPY docker/serve.sh /opt/recipe/serve.sh
COPY docker/entry.sh docker/boot_check.py docker/p2p_check.py docker/p2p_check.sh docker/p2p_probe.cu docker/engram_placement.sh /recipe/
RUN chmod 755 /opt/recipe/serve.sh /recipe/entry.sh /recipe/p2p_check.sh /recipe/engram_placement.sh

# 2. Build modified EXL3, skinny-M MXFP8, decops CUDA extensions & AVX2 CPU-reduce HostShm
RUN set -eux; \
    export CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS="${MAX_JOBS}"; \
    /opt/venv/bin/python3 /opt/assembly/plugin/csrc/exl3/build_standalone.py \
      --out /opt/assembly/plugin/vllm_sm80; \
    /opt/venv/bin/python3 /opt/assembly/plugin/csrc/mxfp8_thin/build_standalone.py \
      --out /opt/assembly/plugin/vllm_sm80; \
    /opt/venv/bin/python3 /opt/assembly/plugin/csrc/decops/build_standalone.py \
      --out /opt/assembly/plugin/vllm_sm80; \
    g++ -std=c++17 -O3 -mavx2 -mfma -mbmi2 -fno-fast-math -shared -fPIC -pthread \
      /opt/assembly/plugin/vllm_sm80/distributed/host_shm_cpu_reduce.cpp \
      -o /opt/assembly/plugin/vllm_sm80/distributed/_host_shm_cpu_reduce.so

# 3. Build fused zero-spill FITQ input-rotation kernel (rot1024_h8.cu) from source
COPY overlay/fitq/rot1024_h8.cu /tmp/fitq-build/rot1024_h8.cu
RUN set -eux; \
    export CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS="${MAX_JOBS}"; \
    PY_INC=$(/opt/venv/bin/python3 -c 'import sysconfig; print(sysconfig.get_path("include"))'); \
    TORCH_DIR=$(/opt/venv/bin/python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent)'); \
    CXX11_ABI=$(/opt/venv/bin/python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))'); \
    nvcc -O3 -std=c++20 --shared -Xcompiler -fPIC \
      -gencode arch=compute_80,code=sm_80 \
      -D_GLIBCXX_USE_CXX11_ABI="${CXX11_ABI}" \
      -I"${PY_INC}" \
      -I"${TORCH_DIR}/include" \
      -I"${TORCH_DIR}/include/torch/csrc/api/include" \
      -L"${TORCH_DIR}/lib" \
      -Xlinker -rpath,"${TORCH_DIR}/lib" \
      -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python \
      /tmp/fitq-build/rot1024_h8.cu \
      -o /opt/assembly/plugin/vllm_sm80/kernels/fitq/librot1024_h8.so; \
    rm -rf /tmp/fitq-build

# 4. Fetch SHA-256-verified FITQ 1.0 (key=262 SyAv, Apache-2.0) TP4 extensions and
#    optional MIT dense MXFP8 r5 extension from pinned upstream commit.
#    Uses Python stdlib (base image omits curl). Set --build-arg FETCH_DENSE_R5=0 to
#    skip dense_r5 and fall back cleanly to source-built mxfp8_thin V5.3.
RUN set -eux; \
    /opt/venv/bin/python3 - <<'PY'
import hashlib, os, pathlib, urllib.request

commit = os.environ.get("UPSTREAM_PREBUILT_COMMIT") or "be8244d8789e5d20080774026c307585e9e527f6"
base = f"https://raw.githubusercontent.com/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx/{commit}/docker/depth-levers-r1"
downloads = [
    (
        f"{base}/fitq/_a4nx_tp4_i512_C.so",
        pathlib.Path("/opt/assembly/plugin/vllm_sm80/kernels/fitq/_a4nx_tp4_i512_C.so"),
        os.environ["FITQ_I512_SHA256"],
    ),
    (
        f"{base}/fitq/_a4nx_tp4_i640_C.so",
        pathlib.Path("/opt/assembly/plugin/vllm_sm80/kernels/fitq/_a4nx_tp4_i640_C.so"),
        os.environ["FITQ_I640_SHA256"],
    ),
]
if os.environ.get("FETCH_DENSE_R5", "1") == "1":
    downloads.append((
        f"{base}/dense/_dsv41_dense_mxfp8_r5.so",
        pathlib.Path("/opt/assembly/plugin/vllm_sm80/kernels/mxfp8_thin/_dsv41_dense_mxfp8_r5.so"),
        os.environ["DENSE_R5_SHA256"],
    ))

for url, out, want in downloads:
    data = urllib.request.urlopen(url, timeout=120).read()
    got = hashlib.sha256(data).hexdigest()
    assert got == want, f"{out.name} SHA-256 mismatch: got {got}, want {want}"
    out.write_bytes(data)
    print(f"Verified {out} ({len(data):,} bytes, sha256={got[:12]})")
PY

# 5. Build-time verification: confirm all built extensions AND model overlay files are present
RUN set -eux; \
    for f in \
      /opt/assembly/plugin/prep_graph_switch \
      /opt/assembly/plugin/vllm_sm80/_exl3_C.abi3.so \
      /opt/assembly/plugin/vllm_sm80/_mxfp8_thin_C.abi3.so \
      /opt/assembly/plugin/vllm_sm80/_decops_C.so \
      /opt/assembly/plugin/vllm_sm80/distributed/_host_shm_cpu_reduce.so \
      /opt/assembly/plugin/vllm_sm80/kernels/fitq/librot1024_h8.so \
      /opt/assembly/plugin/vllm_sm80/kernels/fitq/_a4nx_tp4_i512_C.so \
      /opt/assembly/plugin/vllm_sm80/kernels/fitq/_a4nx_tp4_i640_C.so \
      /opt/assembly/plugin/vllm_sm80/models/deepseek_v41/dspark_depth_policy.json \
      /opt/assembly/plugin/vllm_sm80/models/deepseek_v41/sm80_model.py \
      /opt/assembly/plugin/vllm_sm80/models/deepseek_v41/sm80_attention.py \
      /opt/assembly/plugin/vllm_sm80/models/deepseek_v41/ops/sm80_mhc.py; do \
      test -s "$f"; \
    done; \
    /opt/venv/bin/python3 -c 'import ctypes; ctypes.CDLL("/opt/assembly/plugin/vllm_sm80/distributed/_host_shm_cpu_reduce.so"); import vllm_sm80.envs, vllm_sm80.kernels.fitq.fitq_tp4_hook, vllm_sm80.kernels.mxfp8_thin.dense_r5, vllm_sm80.spec_decode.dspark_suffix, vllm_sm80.models.deepseek_v41.ops.sm80_mhc; print("Build verification OK")'

ENTRYPOINT ["/bin/bash", "/recipe/entry.sh"]
