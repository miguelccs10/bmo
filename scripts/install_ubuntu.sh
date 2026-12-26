#!/usr/bin/env bash
# ==============================================================================
# BMO Showcase Edition — Instalador Nativo para Ubuntu Linux (CPU & NVIDIA GPU)
#
# Uso interativo:
#   ./scripts/install_ubuntu.sh
#
# Uso não interativo:
#   ./scripts/install_ubuntu.sh --device auto --weight medium --skip-apt
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

TARGET_DEVICE=""
WEIGHT=""
SKIP_APT=0
SKIP_OLLAMA_PULL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) TARGET_DEVICE="$2"; shift 2 ;;
        --weight) WEIGHT="$2"; shift 2 ;;
        --skip-apt) SKIP_APT=1; shift ;;
        --skip-ollama-pull) SKIP_OLLAMA_PULL=1; shift ;;
        -h|--help)
            echo "Uso: ./scripts/install_ubuntu.sh [--device auto|cpu|cuda] [--weight small|medium|large] [--skip-apt] [--skip-ollama-pull]"
            exit 0
            ;;
        *) echo "Argumento desconhecido: $1"; exit 1 ;;
    esac
done

echo "============================================================"
echo "  BMO Showcase Edition — Instalador Ubuntu Linux (Offline)"
echo "============================================================"

if [[ -z "$TARGET_DEVICE" ]]; then
    echo "Escolha o perfil de hardware:"
    echo "  1) Auto-detecção (Recomendado: usa NVIDIA CUDA se disponível, senão CPU)"
    echo "  2) Somente CPU (Notebooks / PCs sem GPU dedicada)"
    echo "  3) NVIDIA GPU (CUDA 12.1+)"
    read -rp "Opção [1-3] (padrão 1): " HW_OPT
    case "${HW_OPT:-1}" in
        2) TARGET_DEVICE="cpu" ;;
        3) TARGET_DEVICE="cuda" ;;
        *) TARGET_DEVICE="auto" ;;
    esac
fi

if [[ -z "$WEIGHT" ]]; then
    echo ""
    echo "Escolha o porte dos modelos locais:"
    echo "  1) small  (LLM qwen2.5:1.5b + STT faster-whisper small — ultraleve para CPU)"
    echo "  2) medium (LLM qwen2.5:7b + STT PT-BR — equilibrado, recomendado)"
    echo "  3) large  (LLM qwen2.5:14b + STT distil-whisper-large-v3-ptbr — GPUs >= 12 GB)"
    read -rp "Opção [1-3] (padrão 2): " WT_OPT
    case "${WT_OPT:-2}" in
        1) WEIGHT="small" ;;
        3) WEIGHT="large" ;;
        *) WEIGHT="medium" ;;
    esac
fi

if [[ "$SKIP_APT" -eq 0 ]]; then
    echo ""
    echo "📦 Instalando dependências de sistema Ubuntu (PortAudio, ALSA e PulseAudio)..."
    sudo apt-get update
    sudo apt-get install -y portaudio19-dev python3-venv python3-dev alsa-utils pulseaudio-utils curl
fi

# Resolve se devemos instalar wheels PyTorch CUDA ou CPU
INSTALL_PROFILE="$TARGET_DEVICE"
if [[ "$INSTALL_PROFILE" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        INSTALL_PROFILE="cuda"
    else
        INSTALL_PROFILE="cpu"
    fi
fi

if [[ ! -d ".venv" ]]; then
    echo "🐍 Criando ambiente virtual isolado (.venv)..."
    python3 -m venv .venv
fi

echo "📥 Instalando dependências Python (perfil: ${INSTALL_PROFILE^^})..."
.venv/bin/pip install --upgrade pip
if [[ "$INSTALL_PROFILE" == "cuda" ]]; then
    .venv/bin/pip install -r requirements/gpu.txt
else
    .venv/bin/pip install -r requirements/cpu.txt
fi

echo "🔊 Garantindo voz offline do Piper TTS (pt_BR-faber-medium) em models/piper/..."
mkdir -p models/piper
PIPER_ONNX="models/piper/pt_BR-faber-medium.onnx"
if [[ ! -f "$PIPER_ONNX" ]]; then
    curl -fsSL "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx" -o "$PIPER_ONNX"
    curl -fsSL "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json" -o "${PIPER_ONNX}.json"
fi
echo "   ✅ Voz Piper pronta em ${PIPER_ONNX}"

echo "👂 Verificando modelos base ONNX do OpenWakeWord..."
.venv/bin/python config/setup_oww.py

echo "⚙️  Gerando config/config.yaml..."
.venv/bin/python config/setup_env.py --weight "$WEIGHT" --device "$TARGET_DEVICE"

if [[ "$SKIP_OLLAMA_PULL" -eq 0 ]]; then
    if command -v ollama >/dev/null 2>&1; then
        MODEL_NAME=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('config/config.yaml'))['llm']['local']['model'])")
        echo "🧠 Verificando modelo '${MODEL_NAME}' no Ollama local..."
        ollama pull "$MODEL_NAME" || echo "⚠️  Aviso: inicie 'ollama serve' e execute 'ollama pull ${MODEL_NAME}'."
    else
        echo "💡 Ollama ainda não detectado no host. Instale em https://ollama.com ou utilize Docker Compose (./scripts/start-bmo.sh)."
    fi
fi

echo ""
echo "============================================================"
echo "✨ Instalação da BMO Showcase Edition concluída!"
echo "  • Assistente por voz:          .venv/bin/python -m app.BMO"
echo "  • Modo Push-to-Talk:           .venv/bin/python -m app.BMO --ptt"
echo "  • Modo conversa por texto:     .venv/bin/python -m app.BMO --text"
echo "============================================================"
