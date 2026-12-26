"""
Gerenciador central de áudio do BMO.

Reúne captura com VAD, transcrição (STT), síntese de voz (TTS) e reprodução
em uma interface única usada pelo assistente principal.
"""

import gc
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from bmo_core.audio.capture import AudioCaptureService
from bmo_core.audio.dsp import load_wav_as_float32, suppress_alsa_warnings
from bmo_core.audio.stt import OfflineSTTEngine
from bmo_core.audio.tts import AudioPlayer, OfflineTTSEngine, combine_wav_chunks
from config.config_manager import ConfigManager, get_config


class AudioManager:
    """Coordena captura de microfone, reconhecimento de fala, síntese Piper e saída de som."""

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        init_stt: bool = True,
        init_tts: bool = True,
        init_vad: bool = True,
    ):
        self.config = config_manager or get_config()
        self.stt = OfflineSTTEngine(config_manager=self.config, auto_init=init_stt)
        self.tts = OfflineTTSEngine(config_manager=self.config, auto_init=init_tts)
        self.capture = AudioCaptureService(config_manager=self.config, warmup=init_vad)
        self.player = AudioPlayer(config_manager=self.config)

    @property
    def stt_runtime(self) -> Dict[str, str]:
        return self.stt.runtime

    @property
    def tts_engine(self) -> Optional[str]:
        return self.tts.engine

    def record_with_vad(
        self,
        stream,
        clear_buffer: bool = False,
        initial_audio: Optional[bytes] = None,
    ) -> Tuple[Optional[np.ndarray], float]:
        return self.capture.record_with_vad(
            stream,
            clear_buffer=clear_buffer,
            initial_audio=initial_audio,
        )

    def transcribe(self, audio: Union[str, Path, np.ndarray]) -> Optional[str]:
        return self.stt.transcribe(audio)

    def synthesize_speech(self, text: str) -> Optional[bytes]:
        return self.tts.synthesize_wav_bytes(text)

    def play_wav_bytes(self, wav_bytes: bytes, audio_interface=None) -> bool:
        return self.player.play_wav_bytes(wav_bytes, audio_interface=audio_interface)

    def play_wav_stream(self, wav_chunks: Iterable[bytes], audio_interface=None) -> bool:
        return self.player.play_wav_stream(wav_chunks, audio_interface=audio_interface)

    @staticmethod
    def list_audio_devices() -> Dict[str, List[Dict[str, object]]]:
        return AudioCaptureService.list_audio_devices()

    @staticmethod
    def load_wav_as_float32(audio_path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
        return load_wav_as_float32(audio_path, target_sr=target_sr)

    def cleanup(self) -> None:
        """Descarrega os modelos de áudio da memória RAM e VRAM."""
        self.stt.cleanup()
        self.capture.cleanup()
        self.tts.cleanup()

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                    torch_mod.cuda.ipc_collect()
            except Exception:
                pass

        gc.collect()


__all__ = [
    "AudioManager",
    "combine_wav_chunks",
    "suppress_alsa_warnings",
]
