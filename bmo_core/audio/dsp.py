"""
Utilitários de processamento de sinal de áudio (DSP) e leitura WAV.

Inclui normalização de pico (-2 dBFS), preenchimento curto para falas muito rápidas,
detecção simples de silêncio por energia RMS, leitura/reamostragem WAV em NumPy
e filtro de avisos do ALSA no terminal.
"""

from contextlib import contextmanager
import os
from pathlib import Path
from typing import List, Union
import wave

import numpy as np


@contextmanager
def suppress_alsa_warnings():
    """Oculta avisos de sondagem C/C++ do PortAudio/ALSA no stderr ao listar ou abrir dispositivos."""
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_stderr_fd = os.dup(2)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        try:
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stderr_fd)
        except OSError:
            pass


def process_pcm16_frames(frames: List[bytes], sample_rate: int = 16000) -> np.ndarray:
    """
    Converte blocos PCM de 16 bits em um array float32 normalizado entre [-1.0, 1.0].
    Aplica padding até 0,5 s em falas muito curtas e ajusta o ganho de pico até ~ -2 dBFS
    (limitado a 4x para não estourar ruído de fundo).
    """
    raw_bytes = b"".join(frames)
    audio_data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)

    min_samples = int(sample_rate * 0.5)
    if len(audio_data) < min_samples:
        audio_data = np.pad(audio_data, (0, min_samples - len(audio_data)), mode="constant")

    max_val = float(np.max(np.abs(audio_data))) if len(audio_data) > 0 else 0.0
    if max_val > 100.0:
        target_peak = 26000.0  # margem próxima de -2 dBFS
        scale = min(target_peak / max_val, 4.0)
        audio_data = np.clip(audio_data * scale, -32768.0, 32767.0)

    return (audio_data / 32768.0).astype(np.float32)


def is_array_silent(audio_data: np.ndarray, min_rms: float = 0.003) -> bool:
    """Retorna True se o áudio tiver energia RMS abaixo do mínimo considerado como fala."""
    if audio_data is None or len(audio_data) == 0:
        return True
    rms = float(np.sqrt(np.mean(audio_data.astype(np.float32) ** 2)))
    return rms < min_rms


def load_wav_as_float32(audio_path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
    """Lê um arquivo WAV PCM como array float32 mono na taxa alvo (16 kHz), convertendo em NumPy se necessário."""
    with wave.open(str(audio_path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if not raw:
        return np.zeros(0, dtype=np.float32)

    if width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int8).astype(np.int32) << 16)
        )
        samples = signed.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Largura de amostra WAV não suportada: {width * 8} bits")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.float32)
    else:
        samples = samples.copy()

    if rate != target_sr and len(samples) > 1:
        target_len = max(1, int(round(len(samples) * target_sr / rate)))
        old_idx = np.linspace(0.0, len(samples) - 1, num=len(samples), dtype=np.float64)
        new_idx = np.linspace(0.0, len(samples) - 1, num=target_len, dtype=np.float64)
        samples = np.interp(new_idx, old_idx, samples).astype(np.float32)

    return samples
