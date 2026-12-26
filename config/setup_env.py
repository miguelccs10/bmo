"""
Utilitário para gerar ou atualizar o config/config.yaml conforme o perfil de hardware (CPU ou GPU).
"""

import argparse
from pathlib import Path
import shutil
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config_manager import OLLAMA_MODELS_BY_WEIGHT, build_hardware_profile


def update_config(weight: str = "medium", target_device: str = "auto") -> Path:
    """Ajusta os modelos de LLM e STT no config.yaml reutilizando os perfis do ConfigManager."""
    config_dir = Path(__file__).resolve().parent
    config_path = config_dir / "config.yaml"
    example_path = config_dir / "config.yaml.example"

    if not config_path.exists():
        shutil.copy2(example_path, config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    profile = build_hardware_profile(weight=weight, target_device=target_device)
    cfg["llm"]["local"]["model"] = profile["llm_model"]
    cfg["stt"]["local"].update(profile["stt"])

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    stt_cfg = cfg["stt"]["local"]
    print(f"✅ LLM configurado: Ollama ({cfg['llm']['local']['model']})")
    print(
        f"✅ STT configurado: {stt_cfg['provider']} "
        f"({stt_cfg['model']}) [dispositivo: {profile['resolved_device'].upper()}]"
    )
    print(f"✨ {config_path} atualizado com sucesso!")
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Configurador de hardware e porte dos modelos do BMO")
    parser.add_argument("--weight", choices=list(OLLAMA_MODELS_BY_WEIGHT.keys()), default="medium")
    parser.add_argument("--device", choices=["gpu", "cuda", "cpu", "auto"], default="auto")
    args = parser.parse_args()
    device_arg = "cuda" if args.device == "gpu" else args.device
    update_config(weight=args.weight, target_device=device_arg)


if __name__ == "__main__":
    main()
