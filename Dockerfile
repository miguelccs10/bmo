# ==============================================================================
# BMO Showcase Edition (v5.2) — Dockerfile Enxuto 100% Offline (Ubuntu / Debian)
#
# Build CPU (universal):
#   docker build --build-arg DEVICE_TYPE=cpu -t bmo-showcase:cpu .
#
# Build GPU NVIDIA (CUDA 12.1 — compatível com drivers Ubuntu LTS >= 530/535):
#   docker build --build-arg DEVICE_TYPE=cuda -t bmo-showcase:cuda .
# ==============================================================================

FROM python:3.10-slim-bookworm

ARG DEVICE_TYPE=cpu
ARG PIPER_VOICE=pt_BR-faber-medium

LABEL org.opencontainers.image.title="BMO Showcase Edition" \
      org.opencontainers.image.description="Assistente conversacional BMO 100% offline (Wake-Word, VAD, STT, LLM Local Ollama e Piper TTS) para Ubuntu Linux." \
      org.opencontainers.image.version="5.2.0-showcase" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    TRANSFORMERS_VERBOSITY=error \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HOME=/root/.cache/huggingface \
    TORCH_HOME=/root/.cache/torch \
    BMO_HOME=/app \
    BMO_PIPER_VOICE=/app/models/piper/${PIPER_VOICE}.onnx \
    BMO_DEVICE=${DEVICE_TYPE} \
    OLLAMA_BASE_URL=http://ollama:11434 \
    NO_PROXY=localhost,127.0.0.1,ollama \
    no_proxy=localhost,127.0.0.1,ollama

WORKDIR /app

# 1. Bibliotecas leves de runtime de áudio (PortAudio, ALSA e cliente PulseAudio/PipeWire)
RUN apt-get update && apt-get install -y --no-install-recommends \
    alsa-utils \
    ca-certificates \
    curl \
    libasound2 \
    libasound2-plugins \
    libgomp1 \
    libportaudio2 \
    libpulse0 \
    libsndfile1 \
    pulseaudio-utils \
    && rm -rf /var/lib/apt/lists/*

# 2. Roteamento ALSA -> PulseAudio/PipeWire com fallback ALSA direto
COPY docker/asound.conf /etc/asound.conf

# 3. Instalação enxuta do PyTorch + dependências Python (compila PyAudio e remove gcc/headers na mesma camada)
COPY requirements/common.txt /app/requirements/common.txt
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libasound2-dev \
        portaudio19-dev \
    && pip install --upgrade pip \
    && if [ "$DEVICE_TYPE" = "cuda" ]; then \
        pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
            torch==2.5.1+cu121 torchaudio==2.5.1+cu121; \
    else \
        pip install --extra-index-url https://download.pytorch.org/whl/cpu \
            torch==2.5.1+cpu torchaudio==2.5.1+cpu; \
    fi \
    && pip install -r /app/requirements/common.txt \
    && apt-get purge -y --auto-remove build-essential libasound2-dev portaudio19-dev \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip

# 4. Recursos leves de áudio estático (OpenWakeWord ONNX + voz Piper TTS PT-BR)
#    (Modelos grandes STT/LLM são baixados sob demanda uma única vez nos volumes persistentes)
COPY config/setup_oww.py /app/config/setup_oww.py
RUN python /app/config/setup_oww.py && \
    mkdir -p /app/models/piper && \
    curl -fsSL "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/${PIPER_VOICE}.onnx" \
         -o "/app/models/piper/${PIPER_VOICE}.onnx" && \
    curl -fsSL "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/${PIPER_VOICE}.onnx.json" \
         -o "/app/models/piper/${PIPER_VOICE}.onnx.json"

# 5. Código-fonte essencial da BMO Showcase Edition
COPY app/ /app/app/
COPY bmo_core/ /app/bmo_core/
COPY config/__init__.py \
     config/config_manager.py \
     config/prompts.yaml \
     config/setup_env.py \
     config/config.yaml.example \
     /app/config/
COPY models/custom_models/wake_word/ei_bmo.onnx /app/models/custom_models/wake_word/ei_bmo.onnx

# 6. Entrypoint de inicialização local
COPY docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh && \
    chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["python", "-u", "-m", "app.BMO"]
