"""
Motor offline de reconhecimento de fala (STT).

Suporta execução via Hugging Face Transformers (GPU CUDA FP16) e faster-whisper (CPU INT8),
com descarte rápido de silêncio e filtro básico contra alucinações comuns do Whisper.
"""

import logging
import os
from pathlib import Path
import traceback
from typing import Dict, Optional, Union
import warnings

import numpy as np

from bmo_core.audio.dsp import is_array_silent, load_wav_as_float32
from config.config_manager import ConfigManager, get_config

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    FASTER_WHISPER_AVAILABLE = False


def filter_hallucinations(text: str) -> Optional[str]:
    """Descarta transcrições vazias e frases fantasma que o Whisper costuma gerar em silêncio."""
    cleaned = (text or "").strip()
    phantom_phrases = {"...", "....", "..", ".", "!", "?", "[Música]", "(silêncio)", "(risos)"}
    if not cleaned or cleaned in phantom_phrases:
        return None

    lower = cleaned.lower()
    hallucination_triggers = (
        "legenda por",
        "legendas por",
        "legendas:",
        "subtítulos",
        "transcrição por",
        "obrigado por assistir",
        "curta e compartilhe",
        "inscreva-se",
        "deixe seu like",
        "até o próximo vídeo",
    )
    if any(t in lower for t in hallucination_triggers):
        return None
    return cleaned


class OfflineSTTEngine:
    """Carrega o modelo local de transcrição e converte áudio em 16 kHz para texto em português."""

    def __init__(self, config_manager: Optional[ConfigManager] = None, auto_init: bool = True):
        self.config = config_manager or get_config()
        self.runtime: Dict[str, str] = self.config.resolve_stt_runtime()
        self._whisper_model = None
        self._transformers_pipeline = None
        if auto_init:
            self.initialize()

    def initialize(self) -> None:
        """Inicializa o backend configurado (Transformers ou faster-whisper) com fallback para CPU."""
        self.runtime = self.config.resolve_stt_runtime()
        provider = self.runtime["provider"]
        print(
            f"🎤 Inicializando STT offline: provedor='{provider}', "
            f"modelo='{self.runtime['model']}', dispositivo='{self.runtime['device'].upper()}'"
        )
        if provider in ("transformers", "huggingface"):
            ok = self._init_transformers()
            if not ok and FASTER_WHISPER_AVAILABLE:
                print("   🔄 Fallback automático para faster-whisper em CPU (int8)...")
                self.runtime.update({
                    "provider": "faster-whisper",
                    "model": "small",
                    "device": "cpu",
                    "compute_type": "int8",
                })
                self._init_faster_whisper()
        else:
            self._init_faster_whisper()

    def _init_transformers(self) -> bool:
        if self._transformers_pipeline is not None:
            return True

        try:
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers.*")
            warnings.filterwarnings("ignore", category=UserWarning, module=r"transformers.*")
            logging.getLogger("transformers").setLevel(logging.ERROR)
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()

            device = self.runtime["device"]
            dtype_str = self.runtime["torch_dtype"]
            torch_dtype = torch.float16 if (device == "cuda" and dtype_str in ("float16", "fp16")) else torch.float32
            model_id = self.runtime["model"]
            lang_cfg = self.config.config.stt.local.language
            language = "portuguese" if lang_cfg in ("pt", "pt-br", "ptbr") else lang_cfg

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = AutoModelForSpeechSeq2Seq.from_pretrained(
                        model_id,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                        local_files_only=True,
                    )
                    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
            except Exception:
                print(f"   ⬇️  Modelo '{model_id}' não encontrado no cache local; baixando para uso offline futuro...")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = AutoModelForSpeechSeq2Seq.from_pretrained(
                        model_id,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                    )
                    processor = AutoProcessor.from_pretrained(model_id)

            model.to(device)
            if hasattr(model, "generation_config") and model.generation_config is not None:
                model.generation_config.language = language
                model.generation_config.task = "transcribe"
                model.generation_config.repetition_penalty = 1.2
                model.generation_config.no_repeat_ngram_size = 3
                model.generation_config.forced_decoder_ids = None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._transformers_pipeline = pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor,
                    device=device,
                )
            print(f"   ✅ Transformers STT '{model_id}' pronto em {device.upper()} ({torch_dtype}).")
            return True
        except Exception as exc:
            print(f"   ❌ ERRO ao carregar Transformers STT: {exc}")
            self._transformers_pipeline = None
            return False

    def _init_faster_whisper(self) -> bool:
        if not FASTER_WHISPER_AVAILABLE:
            print("   ❌ faster-whisper não está instalado.")
            return False

        if self._whisper_model is not None:
            return True

        model_id = self.runtime["model"]
        device = self.runtime["device"]
        compute_type = self.runtime["compute_type"]

        try:
            try:
                self._whisper_model = WhisperModel(
                    model_id,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=True,
                )
            except Exception:
                self._whisper_model = WhisperModel(
                    model_id,
                    device=device,
                    compute_type=compute_type,
                )
            print(f"   ✅ faster-whisper '{model_id}' pronto em {device.upper()} ({compute_type}).")
            return True
        except Exception as exc:
            print(f"   ⚠️  Falha ao iniciar faster-whisper em {device.upper()}: {exc}")
            if device == "cuda":
                try:
                    fallback_model = "small" if model_id in ("large-v3-turbo", "large", "large-v3") else model_id
                    self._whisper_model = WhisperModel(fallback_model, device="cpu", compute_type="int8")
                    self.runtime.update({"device": "cpu", "compute_type": "int8", "model": fallback_model})
                    print(f"   ✅ faster-whisper '{fallback_model}' carregado em fallback CPU (int8).")
                    return True
                except Exception as cpu_exc:
                    print(f"   ❌ Falha no fallback CPU do faster-whisper: {cpu_exc}")
            self._whisper_model = None
            return False

    def transcribe(self, audio: Union[str, Path, np.ndarray]) -> Optional[str]:
        """Transcreve um array NumPy float32 em 16 kHz ou um caminho de arquivo WAV."""
        if audio is None:
            return None

        if isinstance(audio, (str, Path)):
            audio_path = str(audio)
            if not os.path.exists(audio_path):
                print(f"❌ Arquivo de áudio não encontrado: {audio_path}")
                return None
            audio_input = load_wav_as_float32(audio_path)
        elif isinstance(audio, np.ndarray):
            audio_input = audio.astype(np.float32, copy=False)
        else:
            print(f"❌ Tipo de entrada inválido para STT: {type(audio)}")
            return None

        if is_array_silent(audio_input):
            return None

        provider = self.runtime.get("provider", "faster-whisper")
        if provider in ("transformers", "huggingface"):
            return self._transcribe_transformers(audio_input)
        return self._transcribe_faster_whisper(audio_input)

    def _transcribe_transformers(self, audio_input: np.ndarray) -> Optional[str]:
        if self._transformers_pipeline is None:
            print("❌ Pipeline Transformers STT não inicializado.")
            return None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = self._transformers_pipeline(audio_input)
            text = result.get("text", "") if isinstance(result, dict) else str(result)
            return filter_hallucinations(text)
        except Exception as exc:
            print(f"❌ ERRO ao transcrever com Transformers: {exc}")
            traceback.print_exc()
            return None

    def _transcribe_faster_whisper(self, audio_input: np.ndarray) -> Optional[str]:
        if self._whisper_model is None:
            print("❌ Motor faster-whisper não inicializado.")
            return None

        try:
            local_cfg = self.config.config.stt.local
            segments, _ = self._whisper_model.transcribe(
                audio_input,
                language=local_cfg.language,
                beam_size=local_cfg.beam_size,
                initial_prompt=local_cfg.initial_prompt,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                temperature=0.0,
            )
            text = " ".join(seg.text for seg in segments)
            return filter_hallucinations(text)
        except Exception as exc:
            print(f"❌ ERRO ao transcrever com faster-whisper: {exc}")
            traceback.print_exc()
            return None

    def cleanup(self) -> None:
        """Libera as referências dos modelos de STT da memória."""
        self._transformers_pipeline = None
        self._whisper_model = None
