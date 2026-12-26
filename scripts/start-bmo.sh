#!/usr/bin/env bash
# ==============================================================================
# Launcher da BMO Showcase Edition para Ubuntu Linux (Docker Compose ou Local)
#
# Uso pós-build (dia a dia — sobe bmo-showcase + bmo-showcase-ollama sem rebuild):
#   ./scripts/start-bmo.sh                 # Auto-detecta GPU NVIDIA ou CPU
#   ./scripts/start-bmo.sh --gpu           # Força perfil NVIDIA CUDA
#   ./scripts/start-bmo.sh --cpu           # Força perfil CPU
#
# Primeiro build ou atualização de código:
#   ./scripts/start-bmo.sh --build
#
# Gerenciamento e diagnóstico da stack:
#   ./scripts/start-bmo.sh --status        # Verifica saúde e uso real de GPU nos containers
#   ./scripts/start-bmo.sh --down          # Encerra os containers e libera VRAM/RAM
#   ./scripts/start-bmo.sh --verbose       # Exibe também os logs internos do motor Ollama
#
# Uso Nativo (.venv no host):
#   ./scripts/start-bmo.sh --local [--cpu | --gpu] [-- args do app.BMO]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

MODE="auto"
BUILD_FLAG=""
RUN_LOCAL=0
VERBOSE=0
ACTION="up"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu|--cuda) MODE="gpu"; shift ;;
        --cpu) MODE="cpu"; shift ;;
        --build) BUILD_FLAG="--build"; shift ;;
        --local) RUN_LOCAL=1; shift ;;
        --verbose) VERBOSE=1; shift ;;
        --down|--stop) ACTION="down"; shift ;;
        --status) ACTION="status"; shift ;;
        -h|--help)
            sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

if [[ "$RUN_LOCAL" -eq 1 ]]; then
    if [[ ! -x ".venv/bin/python" ]]; then
        echo "❌ Ambiente .venv não encontrado. Execute primeiro: ./scripts/install_ubuntu.sh"
        exit 1
    fi
    DEV_ARG="auto"
    [[ "$MODE" == "gpu" ]] && DEV_ARG="cuda"
    [[ "$MODE" == "cpu" ]] && DEV_ARG="cpu"
    echo "🚀 Iniciando BMO Showcase Edition localmente (.venv, dispositivo=${DEV_ARG})..."
    exec .venv/bin/python -m app.BMO --device "$DEV_ARG" "${EXTRA_ARGS[@]}"
fi

# Verificação plug-and-play do Docker Engine + plugins Compose v2 e Buildx no Ubuntu
ensure_docker_dependencies() {
    local missing_pkgs=()
    local use_docker_ce=0
    if dpkg -s docker-ce >/dev/null 2>&1; then
        use_docker_ce=1
    fi

    if ! command -v docker >/dev/null 2>&1; then
        missing_pkgs+=("docker.io" "docker-compose-v2" "docker-buildx")
    else
        if ! docker compose version >/dev/null 2>&1; then
            if [[ "$use_docker_ce" -eq 1 ]]; then
                missing_pkgs+=("docker-compose-plugin")
            else
                missing_pkgs+=("docker-compose-v2")
            fi
        fi
        if ! docker buildx version >/dev/null 2>&1; then
            if [[ "$use_docker_ce" -eq 1 ]]; then
                missing_pkgs+=("docker-buildx-plugin")
            else
                missing_pkgs+=("docker-buildx")
            fi
        fi
    fi

    if [[ "${#missing_pkgs[@]}" -gt 0 ]]; then
        echo "⚠️  Componentes do Docker ausentes neste Ubuntu: ${missing_pkgs[*]}"
        echo "   (No Ubuntu, o pacote 'docker.io' instala o motor Docker sem os plugins Compose v2 e Buildx)."
        if [[ -t 0 ]] && command -v apt-get >/dev/null 2>&1; then
            read -rp "👉 Deseja instalá-los automaticamente agora via APT? [S/n]: " INSTALL_ANS
            if [[ "${INSTALL_ANS:-S}" =~ ^[SsYy]$ ]]; then
                sudo apt-get update
                sudo apt-get install -y "${missing_pkgs[@]}"
            else
                echo "   Instale manualmente com: sudo apt-get update && sudo apt-get install -y ${missing_pkgs[*]}"
                exit 1
            fi
        else
            echo "   Instale com: sudo apt-get update && sudo apt-get install -y ${missing_pkgs[*]}"
            exit 1
        fi
    fi

    if ! docker info >/dev/null 2>&1; then
        echo "❌ Sem permissão para acessar o daemon do Docker (ou serviço parado)."
        echo "   Verifique o serviço ('sudo systemctl start docker') e seu grupo ('sudo usermod -aG docker \$USER && newgrp docker')."
        exit 1
    fi
}

ensure_docker_dependencies

# Verifica status da stack em execução
if [[ "$ACTION" == "status" ]]; then
    echo "=== Containers da Stack BMO Showcase ==="
    docker ps --filter "name=bmo-showcase" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}"
    if docker ps --format '{{.Names}}' | grep -qx 'bmo-showcase-ollama'; then
        echo ""
        echo "=== Processador LLM no Ollama (CPU vs GPU) ==="
        docker exec bmo-showcase-ollama ollama ps || true
    fi
    if docker ps --format '{{.Names}}' | grep -qx 'bmo-showcase'; then
        echo ""
        echo "=== Status CUDA no Container BMO (STT) ==="
        docker exec bmo-showcase python -c "import torch; print('CUDA ativa:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Modo CPU')" || true
    fi
    exit 0
fi

# Encerra todos os containers da stack
if [[ "$ACTION" == "down" ]]; then
    echo "🛑 Encerrando stack Docker da BMO Showcase Edition..."
    exec docker compose -f docker-compose.yml -f docker/compose.linux.yml down "${EXTRA_ARGS[@]}"
fi

# Detecção robusta de GPU física + driver ativo + NVIDIA Container Toolkit
HOST_HAS_GPU=0
DOCKER_HAS_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    HOST_HAS_GPU=1
fi
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi '"nvidia"' || [[ -f "/var/run/cdi/nvidia.yaml" || -f "/etc/cdi/nvidia.yaml" ]]; then
    DOCKER_HAS_NVIDIA=1
fi

if [[ "$MODE" == "auto" ]]; then
    if [[ "$HOST_HAS_GPU" -eq 1 && "$DOCKER_HAS_NVIDIA" -eq 1 ]]; then
        MODE="gpu"
    else
        if [[ "$HOST_HAS_GPU" -eq 1 && "$DOCKER_HAS_NVIDIA" -eq 0 ]]; then
            echo "⚠️  GPU NVIDIA detectada no host, mas o NVIDIA Container Toolkit não está configurado no Docker."
            echo "   Para habilitar GPU nos containers, execute: ./scripts/setup-nvidia-docker.sh"
            echo "   Continuando automaticamente em modo CPU..."
        fi
        MODE="cpu"
    fi
elif [[ "$MODE" == "gpu" ]]; then
    if [[ "$HOST_HAS_GPU" -eq 0 ]]; then
        echo "❌ Modo --gpu solicitado, mas 'nvidia-smi -L' não detectou GPU/driver NVIDIA ativo no host."
        exit 1
    fi
    if [[ "$DOCKER_HAS_NVIDIA" -eq 0 ]]; then
        echo "❌ Modo --gpu solicitado, mas o NVIDIA Container Toolkit não está configurado no Docker."
        echo "   Instale e configure com: ./scripts/setup-nvidia-docker.sh"
        exit 1
    fi
fi

if [[ ! -f "${HOME}/.config/pulse/cookie" ]]; then
    mkdir -p "${HOME}/.config/pulse"
    touch "${HOME}/.config/pulse/cookie"
fi

COMPOSE_FILES=(-f docker-compose.yml -f docker/compose.linux.yml)
if [[ "$MODE" == "gpu" ]]; then
    echo "🎮 Iniciando BMO Showcase Edition via Docker Compose (Ubuntu + NVIDIA CUDA)..."
    export BMO_DEVICE_TYPE="cuda"
    COMPOSE_FILES+=(-f docker/compose.gpu.yml)
else
    echo "💻 Iniciando BMO Showcase Edition via Docker Compose (Ubuntu + CPU)..."
    export BMO_DEVICE_TYPE="cpu"
fi

# Se a imagem correspondente ainda não existir localmente, habilita --build automaticamente
TARGET_IMAGE="bmo-showcase:${BMO_DEVICE_TYPE}"
if [[ -z "$BUILD_FLAG" ]] && ! docker image inspect "$TARGET_IMAGE" >/dev/null 2>&1; then
    echo "📦 Imagem '${TARGET_IMAGE}' ainda não existe localmente; adicionando --build automaticamente..."
    BUILD_FLAG="--build"
fi

# Por padrão exibe apenas os logs limpos da interface do BMO (use --verbose para anexar também o Ollama)
ATTACH_ARGS=(--attach bmo --no-log-prefix)
if [[ "$VERBOSE" -eq 1 ]]; then
    ATTACH_ARGS=(--attach bmo --attach ollama)
fi

exec docker compose "${COMPOSE_FILES[@]}" up $BUILD_FLAG "${ATTACH_ARGS[@]}" "${EXTRA_ARGS[@]}"
