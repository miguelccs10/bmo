"""
Carregamento e validação das configurações do BMO.

Centraliza a leitura do config.yaml (ou config.yaml.example) e prompts.yaml,
aplica variáveis de ambiente opcionais e seleciona automaticamente o perfil
de execução para CPU ou GPU NVIDIA CUDA.
"""

import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field


LOCAL_HOSTNAMES = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "ollama",
    "bmo-ollama",
    "bmo-showcase-ollama",
    "host.docker.internal",
}

OLLAMA_MODELS_BY_WEIGHT = {
    "small": "qwen2.5:1.5b",
    "medium": "qwen2.5:7b",
    "large": "qwen2.5:14b",
}


class ProjectConfig(BaseModel):
    name: str = "BMO Showcase Edition"
    version: str = "5.2.0-showcase"
    user_name: str = "Amigo"


class LLMLocalConfig(BaseModel):
    model: str = "auto"
    base_url: str = "http://localhost:11434"
    timeout: int = Field(default=120, gt=0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_history_turns: int = Field(default=12, ge=0, le=100)
    keep_alive: str = "10m"


class LLMConfig(BaseModel):
    local: LLMLocalConfig = Field(default_factory=LLMLocalConfig)


class PiperTTSConfig(BaseModel):
    voice: str = "pt_BR-faber-medium"
    speaker: Optional[int] = None
    length_scale: float = Field(default=0.85, gt=0.1, le=3.0)
    in_memory: bool = True


class TTSConfig(BaseModel):
    engine: str = "piper"
    piper: PiperTTSConfig = Field(default_factory=PiperTTSConfig)


class STTLocalConfig(BaseModel):
    provider: str = "auto"
    model: str = "auto"
    device: str = "auto"
    compute_type: str = "auto"
    torch_dtype: str = "auto"
    language: str = "pt"
    beam_size: int = Field(default=2, ge=1)
    initial_prompt: str = "Fala em português do Brasil com o assistente BMO."


class STTConfig(BaseModel):
    local: STTLocalConfig = Field(default_factory=STTLocalConfig)


class WakeWordConfig(BaseModel):
    model_path: str = "models/custom_models/wake_word/ei_bmo.onnx"
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    preroll_chunks: int = Field(default=20, ge=3, le=50)
    transition_chunks: int = Field(default=3, ge=1, le=15)
    inference_framework: str = "onnx"


class VADConfig(BaseModel):
    threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    min_speech_duration_ms: int = Field(default=64, gt=0)
    min_silence_duration_ms: int = Field(default=650, gt=0)
    max_recording_seconds: int = Field(default=30, gt=0)
    speech_pad_ms: int = Field(default=300, ge=0)


class RecordingConfig(BaseModel):
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 1280
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None
    buffer_clear_duration_ms: int = Field(default=500, ge=0)
    vad: VADConfig = Field(default_factory=VADConfig)


class PathsConfig(BaseModel):
    base_dir: str = "."
    custom_models: str = "models/custom_models"
    models_dir: str = "models"


class UIConfig(BaseModel):
    console_faces: bool = True


class PromptsConfig(BaseModel):
    system_prompt: str
    errors: Dict[str, str]
    responses: Dict[str, str]


class BMOConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    wake_word: WakeWordConfig = Field(default_factory=WakeWordConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ui: UIConfig = Field(default_factory=UIConfig)


def _has_nvidia_device_node() -> bool:
    """Checagem rápida no Linux para não importar PyTorch à toa em máquinas puramente CPU."""
    return (
        "torch" in sys.modules
        or os.path.exists("/dev/nvidiactl")
        or os.path.exists("/dev/nvidia0")
        or os.path.exists("/proc/driver/nvidia")
        or os.path.exists("/usr/lib/wsl/lib/libcuda.so.1")
    )


def detect_execution_device(requested: str = "auto") -> str:
    """Retorna 'cuda' quando solicitado/automático com GPU NVIDIA ativa, ou 'cpu'."""
    req = (requested or "auto").strip().lower()
    if req == "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return "cpu"

    if not _has_nvidia_device_node():
        return "cpu"

    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def build_hardware_profile(weight: str = "medium", target_device: str = "auto") -> Dict[str, Any]:
    """Gera os parâmetros recomendados de LLM e STT para um porte (small/medium/large) e hardware."""
    resolved_device = detect_execution_device(target_device)
    llm_model = OLLAMA_MODELS_BY_WEIGHT[weight]

    if resolved_device == "cuda" and weight in ("medium", "large"):
        stt_profile = {
            "device": "cuda" if target_device != "auto" else "auto",
            "provider": "transformers",
            "model": "freds0/distil-whisper-large-v3-ptbr",
            "torch_dtype": "float16",
            "compute_type": "int8_float16",
        }
    else:
        stt_profile = {
            "device": resolved_device if target_device != "auto" else "auto",
            "provider": "faster-whisper",
            "model": "small" if weight == "small" else "medium",
            "torch_dtype": "float32",
            "compute_type": "int8_float16" if resolved_device == "cuda" else "int8",
        }

    return {
        "resolved_device": resolved_device,
        "llm_model": llm_model,
        "stt": stt_profile,
    }


class ConfigManager:
    """Gerencia a configuração ativa do BMO e a localização dos modelos locais."""

    def __init__(self, config_dir: Optional[Path] = None):
        if config_dir is None:
            self.base_dir = Path(__file__).resolve().parent.parent
            self.config_dir = self.base_dir / "config"
        else:
            self.config_dir = Path(config_dir).resolve()
            self.base_dir = self.config_dir.parent

        self.config = self._load_config()
        self.prompts = self._load_prompts()
        self.config.paths.base_dir = str(self.base_dir)
        self._apply_env_overrides()
        self._resolve_auto_llm_model()

    def _load_yaml(self, filename: str, fallback_filename: Optional[str] = None) -> Dict[str, Any]:
        file_path = self.config_dir / filename
        if not file_path.exists() and fallback_filename:
            file_path = self.config_dir / fallback_filename
        if not file_path.exists():
            raise FileNotFoundError(f"Arquivo de configuração não encontrado: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _load_config(self) -> BMOConfig:
        data = self._load_yaml("config.yaml", fallback_filename="config.yaml.example")
        return BMOConfig(**data)

    def _load_prompts(self) -> PromptsConfig:
        data = self._load_yaml("prompts.yaml")
        return PromptsConfig(**data)

    def _apply_env_overrides(self) -> None:
        """Sobrescreve opções com variáveis de ambiente quando definidas."""
        env_map = (
            ("OLLAMA_BASE_URL", self.config.llm.local, "base_url", str.strip),
            ("BMO_LLM_MODEL", self.config.llm.local, "model", str.strip),
            ("BMO_DEVICE", self.config.stt.local, "device", lambda s: s.strip().lower()),
            ("BMO_STT_PROVIDER", self.config.stt.local, "provider", lambda s: s.strip().lower()),
            ("BMO_STT_MODEL", self.config.stt.local, "model", str.strip),
            ("BMO_PIPER_VOICE", self.config.tts.piper, "voice", str.strip),
            ("BMO_USER_NAME", self.config.project, "user_name", str.strip),
            ("BMO_WAKE_WORD_MODEL", self.config.wake_word, "model_path", str.strip),
        )
        for env_key, target_obj, attr_name, transform in env_map:
            raw_val = os.getenv(env_key, "")
            if raw_val and raw_val.strip():
                setattr(target_obj, attr_name, transform(raw_val))

        in_idx = os.getenv("BMO_INPUT_DEVICE_INDEX", "").strip()
        if in_idx:
            self.config.recording.input_device_index = int(in_idx)
        out_idx = os.getenv("BMO_OUTPUT_DEVICE_INDEX", "").strip()
        if out_idx:
            self.config.recording.output_device_index = int(out_idx)

    def _resolve_auto_llm_model(self) -> None:
        """Escolhe qwen2.5:7b em GPU CUDA ou qwen2.5:1.5b em CPU quando model='auto'."""
        if (self.config.llm.local.model or "auto").strip().lower() == "auto":
            device = detect_execution_device(self.config.stt.local.device)
            self.config.llm.local.model = "qwen2.5:7b" if device == "cuda" else "qwen2.5:1.5b"

    def resolve_stt_runtime(self) -> Dict[str, str]:
        """Define dispositivo, biblioteca, modelo e precisão do STT conforme o hardware."""
        stt_cfg = self.config.stt.local
        device = detect_execution_device(stt_cfg.device)

        provider = (stt_cfg.provider or "auto").strip().lower()
        if provider == "auto":
            provider = "transformers" if device == "cuda" else "faster-whisper"

        model = (stt_cfg.model or "auto").strip()
        if model == "auto":
            if provider in ("transformers", "huggingface"):
                model = "freds0/distil-whisper-large-v3-ptbr"
            else:
                hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
                model = "medium" if (hf_hub / "models--Systran--faster-whisper-medium").exists() else "small"

        torch_dtype = stt_cfg.torch_dtype
        if torch_dtype == "auto" or (device == "cpu" and torch_dtype in ("float16", "fp16")):
            torch_dtype = "float16" if device == "cuda" else "float32"

        compute_type = stt_cfg.compute_type
        if compute_type == "auto" or (device == "cpu" and "float16" in compute_type):
            compute_type = "int8_float16" if device == "cuda" else "int8"

        return {
            "device": device,
            "provider": provider,
            "model": model,
            "torch_dtype": torch_dtype,
            "compute_type": compute_type,
        }

    def resolve_piper_voice_path(self) -> Optional[Path]:
        """Localiza o arquivo .onnx da voz do Piper nas pastas do projeto ou do usuário."""
        raw_voice = self.config.tts.piper.voice.strip()
        candidates = []

        raw_path = Path(raw_voice).expanduser()
        if raw_voice.endswith(".onnx"):
            candidates.append(raw_path if raw_path.is_absolute() else self.base_dir / raw_path)
            stem_name = raw_path.name
        else:
            stem_name = f"{raw_voice}.onnx"

        xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        candidates.extend([
            self.base_dir / self.config.paths.models_dir / "piper" / stem_name,
            self.base_dir / self.config.paths.custom_models / "piper" / stem_name,
            Path("/app/models/piper") / stem_name,
            xdg_data / "piper_tts" / stem_name,
            xdg_data / "piper" / stem_name,
        ])

        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        return None

    def get_system_prompt(self) -> str:
        """Retorna o prompt de personalidade do BMO preenchido com o nome do usuário."""
        return self.prompts.system_prompt.format(user_name=self.config.project.user_name)

    def get_wake_word_model_path(self) -> Path:
        """Retorna o caminho completo para o modelo ONNX da wake-word."""
        model_path = Path(self.config.wake_word.model_path)
        if not model_path.is_absolute():
            model_path = self.base_dir / model_path
        return model_path


_config_manager: Optional[ConfigManager] = None


def get_config(config_dir: Optional[Path] = None) -> ConfigManager:
    """Retorna a instância compartilhada do ConfigManager."""
    global _config_manager
    if _config_manager is None or config_dir is not None:
        _config_manager = ConfigManager(config_dir=config_dir)
    return _config_manager


def reload_config(config_dir: Optional[Path] = None) -> ConfigManager:
    """Recarrega as configurações a partir dos arquivos em disco."""
    global _config_manager
    _config_manager = ConfigManager(config_dir=config_dir)
    return _config_manager
