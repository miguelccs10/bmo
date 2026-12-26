"""
Captura de microfone, listagem de dispositivos de áudio e detecção de voz (Silero VAD em ONNX).
"""

from collections import deque
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from bmo_core.audio.dsp import process_pcm16_frames, suppress_alsa_warnings
from config.config_manager import ConfigManager, get_config

try:
    with suppress_alsa_warnings():
        import onnxruntime as ort
    ort.set_default_logger_severity(3)
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ort = None
    ONNXRUNTIME_AVAILABLE = False


class OnnxSileroVAD:
    """Executa o modelo silero_vad.onnx local direto pelo ONNX Runtime (sem depender de PyTorch)."""

    def __init__(self, onnx_path: Path):
        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr_cache = np.array(16000, dtype=np.int64)
        self.reset_states()

    def reset_states(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def __call__(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> float:
        arr = np.asarray(audio_chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        sr = self._sr_cache if sample_rate == 16000 else np.array(sample_rate, dtype=np.int64)
        out, self._h, self._c = self.session.run(
            None,
            {"input": arr, "sr": sr, "h": self._h, "c": self._c},
        )
        return float(out.squeeze())


def find_local_silero_onnx() -> Optional[Path]:
    """Localiza o arquivo silero_vad.onnx distribuído junto com o pacote openwakeword."""
    try:
        import openwakeword
        candidate = Path(openwakeword.__file__).resolve().parent / "resources" / "models" / "silero_vad.onnx"
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


class AudioCaptureService:
    """Gerencia a leitura do microfone, segmentação de fala via VAD e listagem de dispositivos."""

    def __init__(self, config_manager: Optional[ConfigManager] = None, warmup: bool = True):
        self.config = config_manager or get_config()
        self._vad_model: Optional[OnnxSileroVAD] = None
        if warmup:
            self.warmup_vad()

    def _ensure_vad(self) -> OnnxSileroVAD:
        if self._vad_model is not None:
            return self._vad_model
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError("onnxruntime não está instalado no ambiente atual.")
        onnx_path = find_local_silero_onnx()
        if onnx_path is None:
            raise RuntimeError("Arquivo silero_vad.onnx não encontrado nos recursos locais do openwakeword.")
        self._vad_model = OnnxSileroVAD(onnx_path)
        return self._vad_model

    def warmup_vad(self) -> None:
        """Carrega e faz uma inferência vazia no Silero VAD para evitar atraso na primeira pergunta."""
        print("👂 Pré-carregando Silero VAD...")
        try:
            vad = self._ensure_vad()
            vad(np.zeros(512, dtype=np.float32), 16000)
            vad.reset_states()
            print("✅ Silero VAD (ONNX Runtime) pronto na memória.")
        except Exception as exc:
            print(f"⚠️  Aviso no carregamento do VAD: {exc}")

    def record_with_vad(
        self,
        stream,
        clear_buffer: bool = False,
        initial_audio: Optional[bytes] = None,
    ) -> Tuple[Optional[np.ndarray], float]:
        """
        Grava a fala do usuário em memória usando o Silero VAD até detectar pausa de silêncio.
        Retorna uma tupla (array_float32_normalizado, duracao_em_segundos).
        """
        vad_config = self.config.config.recording.vad
        vad_model = self._ensure_vad()
        vad_model.reset_states()

        rec_cfg = self.config.config.recording
        sample_rate = rec_cfg.sample_rate
        vad_chunk_size = 512 if sample_rate == 16000 else 256
        bytes_per_vad_chunk = vad_chunk_size * 2

        preroll_chunks: List[bytes] = []
        if initial_audio:
            for i in range(0, len(initial_audio) - bytes_per_vad_chunk + 1, bytes_per_vad_chunk):
                preroll_chunks.append(initial_audio[i:i + bytes_per_vad_chunk])

        if clear_buffer:
            for _ in range(2):
                try:
                    stream.read(rec_cfg.chunk_size, exception_on_overflow=False)
                except Exception:
                    pass

        chunk_duration_ms = (vad_chunk_size / sample_rate) * 1000.0
        min_speech_chunks = max(2, int(vad_config.min_speech_duration_ms / chunk_duration_ms))
        min_silence_chunks = max(1, int(vad_config.min_silence_duration_ms / chunk_duration_ms))
        max_chunks = int(vad_config.max_recording_seconds * sample_rate / vad_chunk_size)
        speech_pad_chunks = max(4, int(vad_config.speech_pad_ms / chunk_duration_ms))
        neg_threshold = max(0.15, vad_config.threshold - 0.15)
        continuous_window_chunks = int(450 / chunk_duration_ms)

        pre_speech_buffer: deque = deque(maxlen=speech_pad_chunks)
        speech_detector_window: deque = deque(maxlen=min_speech_chunks)
        speech_frames: List[bytes] = []
        is_speech_started = False
        consecutive_silence = 0
        total_chunks = 0

        print(f"🎤 Escutando... (VAD ativo, máx {vad_config.max_recording_seconds}s)")
        start_time = time.time()

        try:
            while total_chunks < max_chunks:
                audio_chunk = stream.read(vad_chunk_size, exception_on_overflow=False)
                audio_float = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0
                speech_prob = vad_model(audio_float, sample_rate)
                total_chunks += 1

                if not is_speech_started:
                    pre_speech_buffer.append(audio_chunk)
                    speech_detector_window.append(speech_prob >= vad_config.threshold)

                    if (
                        len(speech_detector_window) == min_speech_chunks
                        and sum(speech_detector_window) >= (min_speech_chunks - 1)
                    ):
                        is_speech_started = True
                        if total_chunks <= continuous_window_chunks and preroll_chunks:
                            speech_frames = list(preroll_chunks) + list(pre_speech_buffer)
                            print("   ✓ Fala contínua detectada (transição acústica preservada)")
                        else:
                            speech_frames = list(pre_speech_buffer)
                            print("   ✓ Fala detectada, gravando...")
                        consecutive_silence = 0
                else:
                    speech_frames.append(audio_chunk)
                    if speech_prob >= neg_threshold:
                        consecutive_silence = 0
                        elapsed = time.time() - start_time
                        print(f"\r\033[2K   🔴 Gravando... {elapsed:.1f}s (VAD: {speech_prob:.2f})", end="", flush=True)
                    else:
                        consecutive_silence += 1
                        if consecutive_silence >= min_silence_chunks:
                            print("\r\033[2K   ✓ Fim de fala detectado pelo VAD.")
                            break
        except KeyboardInterrupt:
            print("\n   Gravação interrompida pelo usuário.")

        recording_duration = time.time() - start_time
        if is_speech_started and speech_frames:
            return process_pcm16_frames(speech_frames, sample_rate), recording_duration

        return None, recording_duration

    @staticmethod
    def list_audio_devices() -> Dict[str, List[Dict[str, object]]]:
        """Lista os dispositivos de entrada e saída encontrados pelo PortAudio/PyAudio."""
        import pyaudio
        with suppress_alsa_warnings():
            pa = pyaudio.PyAudio()
        inputs: List[Dict[str, object]] = []
        outputs: List[Dict[str, object]] = []
        try:
            for idx in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(idx)
                entry = {
                    "index": idx,
                    "name": info.get("name"),
                    "default_sample_rate": int(info.get("defaultSampleRate", 0)),
                    "max_input_channels": int(info.get("maxInputChannels", 0)),
                    "max_output_channels": int(info.get("maxOutputChannels", 0)),
                }
                if entry["max_input_channels"] > 0:
                    inputs.append(entry)
                if entry["max_output_channels"] > 0:
                    outputs.append(entry)
        finally:
            pa.terminate()
        return {"inputs": inputs, "outputs": outputs}

    def cleanup(self) -> None:
        self._vad_model = None
