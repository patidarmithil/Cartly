FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git curl libcurl4-openssl-dev \
    procps util-linux && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir onnxruntime==1.31.0 transformers==5.19.0 tokenizers==0.23.3 numpy==2.1.3 \
    pydantic==2.11.7 pyyaml==6.0.2 httpx==0.27.2 psutil==7.2.2 safetensors==0.8.0 pandas pyarrow qdrant-client \
    huggingface_hub

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUTF8=1
WORKDIR /app
COPY --chown=user . /app
EXPOSE 7860
CMD ["python", "-u", "scripts/bench/space/app.py"]
