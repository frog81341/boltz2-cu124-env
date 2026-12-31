# syntax=docker/dockerfile:1
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

LABEL org.opencontainers.image.source="https://github.com/frog81341/boltz2-cu124-env" \
      org.opencontainers.image.licenses="MIT"

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    BOLTZ_CACHE=/root/.boltz \
    BOLTZ_PREBUILT_IMAGE=1 \
    BOLTZ_CUBLAS_LIB=/opt/boltz_cublas/nvidia/cublas/lib

RUN mkdir -p /root/.boltz /opt/boltz_cublas /opt/boltz_src

# 1) Core Python dependencies (exact pinned versions matching PyTorch 2.4 + CUDA 12.4 + Python 3.11)
RUN pip install --no-deps \
      PyYAML==6.0.2 \
      click==8.1.7 \
      frozendict==2.4.6 \
      joblib==1.4.2 \
      llvmlite==0.44.0 \
      networkx==3.2.1 \
      omegaconf==2.3.0 \
      pandas==2.2.3 \
      python-dateutil==2.9.0.post0 \
      pytz==2024.2 \
      scikit-learn==1.5.2 \
      threadpoolctl==3.5.0 \
      torchmetrics==1.4.3 \
      tqdm==4.67.1 \
      tzdata==2024.2 \
      frozenlist==1.8.0 \
      msgpack==1.2.4 \
      nvidia-ml-py==12.575.51 \
      pillow==11.3.0 \
      platformdirs==4.16.0 \
      setuptools==80.10.2 \
      six==1.17.0 \
      typing-extensions==4.16.0 \
      rdkit==2024.9.4 \
      pytorch-lightning==2.5.5 \
      scipy==1.13.1 \
      opt-einsum==3.4.0 \
      hydra-core==1.3.2 \
      dm-tree==0.1.8 \
      einops==0.8.0 \
      einx==0.3.0 \
      mashumaro==3.14 \
      biopython==1.84 \
      gemmi==0.6.5 \
      chembl-structure-pipeline==1.2.2 \
      ihm==2.13 \
      numba==0.61.0 \
      lightning-utilities==0.15.3 \
      aiohappyeyeballs==2.7.1 \
      aiosignal==1.4.0 \
      fsspec==2026.9.0 \
      antlr4-python3-runtime==4.9.3 \
      modelcif==1.2 \
      fairscale==0.4.13 \
      cuequivariance==0.8.0 \
      cuequivariance-torch==0.8.0 \
      cuequivariance-ops-cu12==0.8.0 \
      cuequivariance-ops-torch-cu12==0.8.0

# 2) Isolated cuBLAS 12.5.3.2 (kept separate from torch's bundled CUDA libs; loaded via LD_PRELOAD at runtime)
RUN pip install --no-deps --target /opt/boltz_cublas nvidia-cublas-cu12==12.5.3.2 && \
    test -f /opt/boltz_cublas/nvidia/cublas/lib/libcublas.so.12 && \
    test -f /opt/boltz_cublas/nvidia/cublas/lib/libcublasLt.so.12 && \
    nm -D /opt/boltz_cublas/nvidia/cublas/lib/libcublas.so.12 | grep -q cublasGemmGroupedBatchedEx

# 3) MIT-licensed Boltz-2 package from pinned upstream commit
RUN git clone --filter=blob:none --no-checkout https://github.com/metanova-labs/nova.git /tmp/nova_sparse && \
    cd /tmp/nova_sparse && \
    git sparse-checkout init --cone && \
    git sparse-checkout set external_tools/boltz && \
    git checkout 888e7e4618ba1ec91764ea99ea894de0aeb030df && \
    cp -a /tmp/nova_sparse/external_tools/boltz/. /opt/boltz_src/ && \
    cd / && rm -rf /tmp/nova_sparse && \
    pip install --no-deps --no-build-isolation -e /opt/boltz_src

# 4) Build-time CPU-safe verification + recorded environment manifest
COPY verify_env.py /opt/verify_env.py
RUN python3 /opt/verify_env.py --out-json /opt/boltz_env_manifest.json && \
    pip freeze > /opt/boltz_pip_freeze.txt
