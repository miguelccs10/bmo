#!/usr/bin/env bash
# ==============================================================================
# BMO Showcase Edition — Diagnóstico e Instalação Segura do NVIDIA Container Toolkit
# Segue estritamente as diretrizes oficiais da NVIDIA para Ubuntu Linux:
#   - Verifica driver NVIDIA ativo no host (nunca instala driver de kernel headless)
#   - Bloqueia a armadilha do Docker via Snap (confinamento AppArmor impede /dev/nvidia*)
#   - Repositório APT oficial assinado em /usr/share/keyrings/
#   - Merge seguro de /etc/docker/daemon.json via 'nvidia-ctk runtime configure'
#   - Geração de especificação CDI (/etc/cdi/nvidia.yaml)
#   - Confirmação explícita antes de reiniciar o daemon Docker
#
# Uso:
#   ./scripts/setup-nvidia-docker.sh --check          # Apenas diagnóstico (sem sudo)
#   ./scripts/setup-nvidia-docker.sh                  # Instala/configura com confirmação
#   ./scripts/setup-nvidia-docker.sh --yes            # Modo não interativo
# ==============================================================================
set -euo pipefail

CHECK_ONLY=0
AUTO_YES=0

for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --yes|-y) AUTO_YES=1 ;;
        -h|--help)
            echo "Uso: ./scripts/setup-nvidia-docker.sh [--check] [--yes]"
            exit 0
            ;;
        *) echo "Argumento desconhecido: $arg"; exit 1 ;;
    esac
done

echo "============================================================"
echo "  BMO Showcase — Verificação NVIDIA Container Toolkit (Ubuntu)"
echo "============================================================"

# 1. Verifica driver NVIDIA do host (pré-requisito obrigatório da NVIDIA)
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "❌ Nenhuma GPU NVIDIA ativa ou driver de kernel não carregado ('nvidia-smi -L' falhou)."
    echo "   Instale o driver oficial no Ubuntu (ex.: 'sudo ubuntu-drivers install' + reboot)"
    echo "   ou execute o BMO normalmente em modo CPU ('./scripts/start-bmo.sh --cpu')."
    exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1)"
echo "✅ GPU e Driver do host ativos: ${GPU_INFO}"

# 2. Verifica se o Docker está instalado e previne a armadilha do Snap Docker
if ! command -v docker >/dev/null 2>&1; then
    echo "❌ Docker não encontrado. Instale o Docker Engine oficial via APT (docker-ce)."
    exit 1
fi

DOCKER_BIN="$(command -v docker)"
if [[ "$DOCKER_BIN" == /snap/* ]] || (command -v snap >/dev/null 2>&1 && snap list docker >/dev/null 2>&1); then
    echo "❌ ATENÇÃO: Docker instalado via pacote Snap detectado!"
    echo "   O confinamento do Snap impede o acesso aos dispositivos /dev/nvidia* e ignora /etc/docker/daemon.json."
    echo "   Remova o Snap ('sudo snap remove --purge docker') e instale o pacote oficial 'docker-ce' via APT."
    exit 1
fi
echo "✅ Instalação Docker compatível detectada (${DOCKER_BIN})"

# 3. Verifica idempotentemente se o runtime NVIDIA / CDI já está ativo no Docker
RUNTIME_OK=0
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi '"nvidia"'; then
    RUNTIME_OK=1
fi

CDI_OK=0
if [[ -f "/etc/cdi/nvidia.yaml" || -f "/var/run/cdi/nvidia.yaml" ]]; then
    CDI_OK=1
fi

if [[ "$RUNTIME_OK" -eq 1 ]]; then
    echo "✅ Runtime 'nvidia' já registrado no daemon do Docker (CDI=${CDI_OK})."
    if [[ "$CHECK_ONLY" -eq 1 ]]; then
        exit 0
    fi
    echo "✨ Nenhuma alteração necessária no sistema!"
    exit 0
fi

echo "⚠️  O runtime 'nvidia' ainda NÃO está configurado no Docker."
if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "   Execute './scripts/setup-nvidia-docker.sh' para instalar e configurar automaticamente."
    exit 2
fi

if [[ "$AUTO_YES" -eq 0 ]]; then
    echo ""
    echo "Este script executará os passos oficiais da NVIDIA:"
    echo "  1. Adicionar repositório APT assinado 'nvidia-container-toolkit'"
    echo "  2. Instalar 'nvidia-container-toolkit'"
    echo "  3. Mesclar runtime via 'sudo nvidia-ctk runtime configure --runtime=docker' (preserva daemon.json)"
    echo "  4. Gerar especificação CDI em '/etc/cdi/nvidia.yaml'"
    echo "  5. Reiniciar o serviço Docker ('sudo systemctl restart docker' — reinicia containers ativos)"
    read -rp "Deseja prosseguir? [s/N]: " CONFIRM
    if [[ ! "${CONFIRM,,}" =~ ^(s|sim|y|yes)$ ]]; then
        echo "Operação cancelada pelo usuário."
        exit 0
    fi
fi

echo ""
echo "📦 [1/4] Configurando repositório oficial assinado da NVIDIA..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2

KEYRING="/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o "$KEYRING"
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=${KEYRING}] https://#g" \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

echo "📥 [2/4] Instalando pacote nvidia-container-toolkit..."
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit

echo "⚙️  [3/4] Configurando Docker runtime (nvidia-ctk) e especificação CDI..."
sudo nvidia-ctk runtime configure --runtime=docker
sudo mkdir -p /etc/cdi
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml >/dev/null 2>&1 || true

echo "🔄 [4/4] Reiniciando daemon do Docker..."
sudo systemctl restart docker

if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi '"nvidia"'; then
    echo "✅ NVIDIA Container Toolkit instalado e validado com sucesso no Docker!"
else
    echo "❌ O runtime 'nvidia' não apareceu em 'docker info'. Verifique '/etc/docker/daemon.json'."
    exit 1
fi
