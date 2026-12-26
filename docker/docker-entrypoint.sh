#!/usr/bin/env bash
set -euo pipefail

if [ -s "/tmp/pulse-cookie" ]; then
    export PULSE_COOKIE="/tmp/pulse-cookie"
fi

echo "============================================================"
echo "  BMO — Inicialização do Container (Offline)"
echo "============================================================"

if [ -n "${PULSE_SERVER:-}" ]; then
    if pactl info >/dev/null 2>&1; then
        echo "✅ Áudio Ubuntu: conectado via PulseAudio/PipeWire"
    else
        echo "⚠️  Socket PulseAudio não respondeu; usando fallback ALSA (/dev/snd)."
    fi
elif [ -d "/dev/snd" ]; then
    echo "🔊 Áudio Ubuntu: dispositivos ALSA detectados em /dev/snd."
fi

# Único passo Python de preparação: usa diretamente o ConfigManager do projeto
# para exibir o perfil resolvido e garantir os modelos STT e LLM nos volumes locais.
python - <<'PYEOF'
import json
import os
import time
import urllib.request
from huggingface_hub import snapshot_download
from config.config_manager import get_config

cfg = get_config()
stt_rt = cfg.resolve_stt_runtime()
device = stt_rt["device"]
llm_model = cfg.config.llm.local.model
ollama_url = cfg.config.llm.local.base_url.rstrip("/")
piper_path = cfg.resolve_piper_voice_path()
auto_pull = os.getenv("BMO_AUTO_PULL_MODEL", "true").strip().lower() == "true"

if device == "cuda":
    import torch
    props = torch.cuda.get_device_properties(0)
    print(f"🎮 Aceleração GPU ativa: {props.name} ({props.total_memory / (1024 ** 3):.1f} GB VRAM)")
else:
    print("💻 Dispositivo ativo: CPU")

print(f"✅ LLM Local:   {llm_model} @ {ollama_url}")
print(f"✅ STT Offline: {stt_rt['provider']} ({stt_rt['model']}) [{device.upper()}]")
print(f"✅ TTS Offline: piper ({piper_path.name if piper_path else cfg.config.tts.piper.voice})")

if auto_pull:
    model_name = stt_rt["model"]
    repo_id = model_name if "/" in model_name else f"Systran/faster-whisper-{model_name}"
    allow_patterns = (
        ["*.json", "*.safetensors", "*.txt"]
        if stt_rt["provider"] in ("transformers", "huggingface")
        else None
    )
    try:
        snapshot_download(repo_id, local_files_only=True, allow_patterns=allow_patterns)
        print(f"✅ Modelo STT '{model_name}' pronto no volume de cache local.")
    except Exception:
        print(f"⬇️  Baixando modelo STT '{model_name}' no volume de cache (apenas na 1ª execução)...")
        snapshot_download(repo_id, allow_patterns=allow_patterns)
        print(f"✅ Modelo STT '{model_name}' salvo para uso offline!")

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ollama_ready = False
for _ in range(30):
    try:
        with opener.open(f"{ollama_url}/api/tags", timeout=2) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        ollama_ready = True
        break
    except Exception:
        time.sleep(2)

if not ollama_ready:
    print(f"⚠️  Ollama não respondeu após 60s em {ollama_url}.")
elif auto_pull:
    installed = [m.get("name", "") for m in tags_data.get("models", [])]
    if any(name == llm_model or name == f"{llm_model}:latest" for name in installed):
        print(f"✅ Modelo LLM '{llm_model}' pronto no cache local do Ollama.")
    else:
        print(f"⬇️  Baixando modelo '{llm_model}' no Ollama local (apenas na 1ª execução)...")
        req = urllib.request.Request(
            f"{ollama_url}/api/pull",
            data=json.dumps({"name": llm_model, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_status = ""
        with opener.open(req, timeout=1800) as resp:
            for line in resp:
                if not line.strip():
                    continue
                status = json.loads(line.decode("utf-8")).get("status", "")
                if status and status != last_status:
                    print(f"   [Ollama] {status}", flush=True)
                    last_status = status
        print(f"✅ Modelo '{llm_model}' pronto para uso offline!")
PYEOF

echo "🚀 Iniciando interface do BMO..."
exec "$@"
