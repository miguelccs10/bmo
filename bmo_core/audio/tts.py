"""
Síntese de voz offline em memória (Piper TTS) e reprodução de áudio no Linux.
"""

import io
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Iterable, List, Optional
import warnings
import wave

from bmo_core.audio.dsp import suppress_alsa_warnings
from config.config_manager import ConfigManager, get_config

PIPER_PYTHON_AVAILABLE = False
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            from piper_tts.voice import PiperVoice
            from piper_tts.config import SynthesisConfig
        except ImportError:
            from piper.voice import PiperVoice
            from piper.config import SynthesisConfig
    PIPER_PYTHON_AVAILABLE = True
except ImportError:
    PiperVoice = None
    SynthesisConfig = None


def combine_wav_chunks(wav_chunks: List[bytes]) -> Optional[bytes]:
    """Junta vários buffers WAV gerados em memória em um único arquivo WAV contínuo."""
    valid_chunks = [c for c in wav_chunks if c and len(c) > 44]
    if not valid_chunks:
        return None
    if len(valid_chunks) == 1:
        return valid_chunks[0]

    params = None
    pcm_parts: List[bytes] = []
    for chunk in valid_chunks:
        with wave.open(io.BytesIO(chunk), "rb") as wf:
            if params is None:
                params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
            pcm_parts.append(wf.readframes(wf.getnframes()))

    if params is None:
        return None

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        out_wf.setnchannels(params[0])
        out_wf.setsampwidth(params[1])
        out_wf.setframerate(params[2])
        out_wf.writeframes(b"".join(pcm_parts))
    return out_buf.getvalue()


class OfflineTTSEngine:
    """Gera fala em português brasileiro localmente usando o modelo ONNX do Piper TTS."""

    def __init__(self, config_manager: Optional[ConfigManager] = None, auto_init: bool = True):
        self.config = config_manager or get_config()
        self.engine: Optional[str] = self.config.config.tts.engine
        self.piper_voice = None
        self.piper_voice_path: Optional[Path] = None
        if auto_init:
            self.initialize()

    def initialize(self) -> None:
        """Carrega o modelo de voz do Piper na RAM (ou prepara o executável CLI como alternativa)."""
        if self.engine != "piper":
            print(f"⚠️  Motor TTS não suportado: '{self.engine}'. Usando 'piper'.")
            self.engine = "piper"

        self.piper_voice_path = self.config.resolve_piper_voice_path()
        piper_bin = self.resolve_piper_bin()
        if self.piper_voice_path is None:
            print(
                f"⚠️  Modelo de voz Piper ('{self.config.config.tts.piper.voice}') não encontrado localmente. "
                "Execute scripts/install_ubuntu.sh para baixá-lo para models/piper/."
            )
            return

        if self.config.config.tts.piper.in_memory and PIPER_PYTHON_AVAILABLE:
            try:
                self.piper_voice = PiperVoice.load(str(self.piper_voice_path))
                print(f"🔊 Piper TTS carregado em memória: '{self.piper_voice_path.name}'")
                return
            except Exception as exc:
                print(f"⚠️  Aviso ao carregar PiperVoice em memória ({exc}); usando binário CLI.")

        if piper_bin:
            print(f"🔊 Piper TTS configurado via CLI: '{self.piper_voice_path.name}'")
        else:
            print("❌ Piper TTS indisponível (nem API Python nem binário CLI encontrados).")
            self.engine = None

    @staticmethod
    def resolve_piper_bin() -> Optional[str]:
        found = shutil.which("piper")
        if found:
            return found
        venv_bin = Path(sys.prefix) / "bin" / "piper"
        if venv_bin.exists():
            return str(venv_bin)
        return None

    def synthesize_wav_bytes(self, text: str) -> Optional[bytes]:
        """Converte texto diretamente em bytes WAV PCM de 16 bits na memória RAM."""
        clean_text = (text or "").strip()
        if not clean_text:
            return None
        if not self.engine or self.piper_voice_path is None:
            print(f"⚠️  {self.config.prompts.responses['tts_offline']}")
            return None

        piper_cfg = self.config.config.tts.piper

        if self.piper_voice is not None and SynthesisConfig is not None:
            try:
                syn_cfg = SynthesisConfig(
                    speaker_id=piper_cfg.speaker,
                    length_scale=piper_cfg.length_scale,
                )
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    self.piper_voice.synthesize_wav(clean_text, wf, syn_config=syn_cfg)
                wav_bytes = buf.getvalue()
                if len(wav_bytes) > 44:
                    return wav_bytes
            except Exception as exc:
                print(f"⚠️  Falha na síntese Piper em memória ({exc}); tentando CLI...")

        piper_bin = self.resolve_piper_bin()
        if not piper_bin:
            print("❌ Executável Piper TTS não encontrado.")
            return None

        try:
            cmd = [piper_bin, "--model", str(self.piper_voice_path), "--output_file", "-"]
            if piper_cfg.length_scale != 1.0:
                cmd.extend(["--length_scale", str(piper_cfg.length_scale)])
            if piper_cfg.speaker is not None:
                cmd.extend(["--speaker", str(piper_cfg.speaker)])

            proc = subprocess.run(cmd, input=clean_text.encode("utf-8"), capture_output=True)
            if proc.returncode != 0 or len(proc.stdout) <= 44:
                err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
                print(f"❌ ERRO no Piper CLI: {err_msg}")
                return None
            return proc.stdout
        except Exception as exc:
            print(f"❌ ERRO ao executar Piper TTS: {exc}")
            return None

    def cleanup(self) -> None:
        self.piper_voice = None


class AudioPlayer:
    """Reproduz áudio WAV direto da memória via PyAudio, com fallback para paplay/aplay."""

    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = config_manager or get_config()

    @staticmethod
    def _acquire_pyaudio(audio_interface=None):
        if audio_interface is not None:
            return audio_interface, False
        import pyaudio
        with suppress_alsa_warnings():
            return pyaudio.PyAudio(), True

    @staticmethod
    def _play_via_pipe(wav_bytes: bytes) -> bool:
        for player_cmd in (["paplay"], ["aplay", "-q", "-"]):
            if shutil.which(player_cmd[0]):
                res = subprocess.run(player_cmd, input=wav_bytes, capture_output=True)
                if res.returncode == 0:
                    return True
        return False

    def play_wav_stream(self, wav_chunks: Iterable[bytes], audio_interface=None) -> bool:
        """
        Toca uma ou mais frases WAV em memória mantendo um único stream PyAudio aberto,
        evitando pausas bruscas ou estalos entre uma frase e outra.
        """
        output_device = self.config.config.recording.output_device_index
        pa = None
        owns_pa = False
        out_stream = None
        stream_params = None
        played_any = False

        try:
            for wav_bytes in wav_chunks:
                if not wav_bytes or len(wav_bytes) <= 44:
                    continue

                if pa is None:
                    try:
                        pa, owns_pa = self._acquire_pyaudio(audio_interface)
                    except Exception:
                        pa = False

                if pa is not False:
                    try:
                        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                            cur_params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
                            if out_stream is None or cur_params != stream_params:
                                if out_stream is not None:
                                    out_stream.stop_stream()
                                    out_stream.close()
                                open_kwargs = {
                                    "format": pa.get_format_from_width(cur_params[1]),
                                    "channels": cur_params[0],
                                    "rate": cur_params[2],
                                    "output": True,
                                }
                                if output_device is not None:
                                    open_kwargs["output_device_index"] = output_device
                                out_stream = pa.open(**open_kwargs)
                                stream_params = cur_params

                            chunk = wf.readframes(1024)
                            while chunk:
                                out_stream.write(chunk)
                                chunk = wf.readframes(1024)
                            played_any = True
                            continue
                    except Exception as exc:
                        if output_device is not None:
                            print(f"⚠️  Falha na reprodução PyAudio no dispositivo [{output_device}]: {exc}")
                        if out_stream is not None:
                            try:
                                out_stream.stop_stream()
                                out_stream.close()
                            except Exception:
                                pass
                            out_stream = None
                        pa = False

                if self._play_via_pipe(wav_bytes):
                    played_any = True
        finally:
            if out_stream is not None:
                try:
                    out_stream.stop_stream()
                    out_stream.close()
                except Exception:
                    pass
            if owns_pa and pa not in (None, False):
                try:
                    pa.terminate()
                except Exception:
                    pass

        return played_any

    def play_wav_bytes(self, wav_bytes: bytes, audio_interface=None) -> bool:
        """Toca um único buffer WAV em memória."""
        if not wav_bytes or len(wav_bytes) <= 44:
            return False
        return self.play_wav_stream([wav_bytes], audio_interface=audio_interface)
