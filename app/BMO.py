"""
Ponto de entrada principal do assistente conversacional offline BMO.
"""

import argparse
from collections import deque
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
from typing import Deque, Iterator, List, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.config_manager import ConfigManager, get_config
from bmo_core.agent.agent_executor import (
    BMOAgent,
    clean_response_for_speech,
    extract_ready_sentences,
)
from bmo_core.services.audio_manager import (
    AudioManager,
    combine_wav_chunks,
    suppress_alsa_warnings,
)
from bmo_core.services.display_manager import DisplayManager


def sanitize_question(text: str) -> str:
    """Limpa a transcrição e remove o prefixo 'Ei, BMO' caso tenha saído junto na fala."""
    if not text:
        return ""
    cleaned = text.strip()
    pattern = r"^(?:(?:ei|hey|oi|olá|ola)\s*[,\.!\?\-:]?\s*)?\bbmo\b[\s,\.!\?\-:]*"
    cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def extract_transition_audio(preroll_chunks: Deque[bytes], transition_count: int = 3) -> bytes:
    """
    Recupera os blocos finais do buffer de pré-rolagem (~240 ms) logo após o disparo
    da wake-word, evitando cortar a primeira sílaba de perguntas ditas sem pausa.
    """
    if not preroll_chunks or transition_count <= 0:
        return b""
    chunks = list(preroll_chunks)
    selected = chunks[-transition_count:] if len(chunks) >= transition_count else chunks
    return b"".join(selected)


def clear_audio_buffer(stream, rate: int, chunk: int, clear_duration_ms: int) -> None:
    """Descarta quadros residuais do microfone após a fala do BMO para evitar eco."""
    if stream is None or clear_duration_ms <= 0:
        return
    frames_to_clear = int(rate / chunk * (clear_duration_ms / 1000.0))
    for _ in range(frames_to_clear):
        try:
            stream.read(chunk, exception_on_overflow=False)
        except OSError:
            pass


class BMOAssistant:
    """Coordena os modos de interação por voz e por texto do BMO."""

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        need_stt: bool = True,
        need_tts: bool = True,
        need_vad: bool = True,
    ):
        self.config = config_manager or get_config()
        self.display = DisplayManager(enabled=self.config.config.ui.console_faces)
        self.audio_manager = AudioManager(
            config_manager=self.config,
            init_stt=need_stt,
            init_tts=need_tts,
            init_vad=need_vad,
        )
        self.agent = BMOAgent(config_manager=self.config)

        self._pa = None
        self._audio_stream = None
        self._oww_model = None
        self._is_shutting_down = False

    def _pause_mic_for_playback(self) -> bool:
        """Pausa a captura do microfone enquanto o BMO está falando."""
        if self._audio_stream is not None and self._audio_stream.is_active():
            self._audio_stream.stop_stream()
            return True
        return False

    def _resume_mic_after_playback(self, was_paused: bool) -> None:
        """Reativa o microfone e limpa o buffer residual após o término da reprodução."""
        if was_paused and self._audio_stream is not None:
            rec_cfg = self.config.config.recording
            self._audio_stream.start_stream()
            clear_audio_buffer(
                self._audio_stream,
                rate=rec_cfg.sample_rate,
                chunk=rec_cfg.chunk_size,
                clear_duration_ms=rec_cfg.buffer_clear_duration_ms,
            )

    def speak_and_play(
        self,
        text: str,
        output_wav: Optional[str] = None,
        play_audio: bool = True,
    ) -> Optional[str]:
        """Sintetiza uma frase com o Piper TTS em memória e reproduz na saída de som."""
        self.display.update("speaking", "Sintetizando voz...")
        wav_bytes = self.audio_manager.synthesize_speech(text)
        if not wav_bytes:
            self.display.update("neutral")
            return None

        saved_path: Optional[str] = None
        if output_wav is not None:
            out_path = Path(output_wav)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)
            saved_path = str(out_path)

        was_paused = False
        try:
            if play_audio:
                was_paused = self._pause_mic_for_playback()
                self.display.update("speaking", "Falando...")
                self.audio_manager.play_wav_bytes(wav_bytes, audio_interface=self._pa)
        finally:
            if play_audio:
                self._resume_mic_after_playback(was_paused)
            self.display.update("neutral")

        return saved_path

    def stream_reply_and_speak(
        self,
        user_question: str,
        speak: bool = True,
        output_wav: Optional[str] = None,
        play_audio: bool = True,
    ) -> str:
        """
        Exibe a resposta do modelo em tempo real no terminal e, quando a voz está ativa,
        sintetiza e reproduz cada frase concluída em paralelo na memória RAM.
        """
        self.display.update("thinking", "Pensando...")

        if not speak:
            chunks: List[str] = []
            started_output = False
            for token in self.agent.stream_run(user_question):
                if not started_output:
                    self.display.clear_line()
                    sys.stdout.write("🤖 BMO: ")
                    started_output = True
                sys.stdout.write(token)
                sys.stdout.flush()
                chunks.append(token)
            if started_output:
                sys.stdout.write("\n")
                sys.stdout.flush()
            self.display.update("neutral")
            return clean_response_for_speech("".join(chunks))

        sentence_queue: queue.Queue[Optional[str]] = queue.Queue()
        wav_queue: queue.Queue[Optional[bytes]] = queue.Queue()
        collected_wavs: List[bytes] = []

        def _tts_worker() -> None:
            while True:
                sentence = sentence_queue.get()
                if sentence is None:
                    if play_audio:
                        wav_queue.put(None)
                    break
                wav_bytes = self.audio_manager.synthesize_speech(sentence)
                if wav_bytes:
                    if output_wav is not None:
                        collected_wavs.append(wav_bytes)
                    if play_audio:
                        wav_queue.put(wav_bytes)

        def _iter_wav_queue() -> Iterator[bytes]:
            while True:
                item = wav_queue.get()
                if item is None:
                    break
                yield item

        def _player_worker() -> None:
            self.audio_manager.play_wav_stream(_iter_wav_queue(), audio_interface=self._pa)

        was_paused = self._pause_mic_for_playback() if play_audio else False
        tts_thread = threading.Thread(target=_tts_worker, name="bmo-tts-stream", daemon=True)
        player_thread = (
            threading.Thread(target=_player_worker, name="bmo-audio-play", daemon=True)
            if play_audio
            else None
        )

        tts_thread.start()
        if player_thread is not None:
            player_thread.start()

        all_tokens: List[str] = []
        sentence_buf = ""
        started_output = False

        try:
            for token in self.agent.stream_run(user_question):
                if not started_output:
                    self.display.clear_line()
                    sys.stdout.write("🤖 BMO: ")
                    started_output = True
                sys.stdout.write(token)
                sys.stdout.flush()

                all_tokens.append(token)
                sentence_buf += token
                ready_sentences, sentence_buf = extract_ready_sentences(sentence_buf)
                for sent in ready_sentences:
                    sentence_queue.put(sent)

            if started_output:
                sys.stdout.write("\n")
                sys.stdout.flush()

            tail = clean_response_for_speech(sentence_buf)
            if tail:
                sentence_queue.put(tail)
        finally:
            sentence_queue.put(None)
            tts_thread.join()
            if player_thread is not None:
                player_thread.join()
            if play_audio:
                self._resume_mic_after_playback(was_paused)
            self.display.update("neutral")

        if output_wav is not None and collected_wavs:
            combined = combine_wav_chunks(collected_wavs)
            if combined:
                out_path = Path(output_wav)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(combined)

        return clean_response_for_speech("".join(all_tokens))

    def process_audio_turn(
        self,
        question_audio: np.ndarray,
        output_wav: Optional[str] = None,
        play_audio: bool = True,
    ) -> Optional[str]:
        """Executa o fluxo completo de um turno falado: transcrição -> resposta LLM -> fala."""
        self.display.update("thinking", "Transcrevendo fala...")
        raw_question = self.audio_manager.transcribe(question_audio)

        if not raw_question:
            self.display.clear_line()
            msg = self.config.prompts.errors["audio_empty"]
            print(f"⚠️  {msg}")
            self.speak_and_play(msg, output_wav=output_wav, play_audio=play_audio)
            return None

        user_question = sanitize_question(raw_question)
        if not user_question:
            self.display.clear_line()
            print(f"   (Apenas wake-word detectada: '{raw_question}'. Voltando a escutar...)")
            return None

        self.display.clear_line()
        print(f"🗣️  Você disse: '{user_question}'")
        reply = self.stream_reply_and_speak(
            user_question,
            speak=True,
            output_wav=output_wav,
            play_audio=play_audio,
        )
        return reply or None

    def conversation_cycle(self, initial_audio: Optional[bytes] = None) -> Optional[str]:
        """Captura uma pergunta do microfone via VAD e responde por voz."""
        print("\n💡 BMO ativado!")
        self.display.update("listening", "Ouvindo sua pergunta...")

        question_audio, _ = self.audio_manager.record_with_vad(
            self._audio_stream,
            clear_buffer=False,
            initial_audio=initial_audio,
        )
        self.display.clear_line()
        if question_audio is None:
            print("   Nenhuma fala detectada. Voltando ao modo de escuta.")
            return None

        return self.process_audio_turn(question_audio, play_audio=True)

    def _open_microphone_stream(self) -> None:
        import pyaudio

        with suppress_alsa_warnings():
            self._pa = pyaudio.PyAudio()
        rec_cfg = self.config.config.recording
        in_dev = rec_cfg.input_device_index
        out_dev = rec_cfg.output_device_index

        if in_dev is not None:
            info = self._pa.get_device_info_by_index(in_dev)
            print(f"🎤 Microfone configurado: [{in_dev}] {info['name']}")
        else:
            print("🎤 Microfone configurado: [padrão do sistema Ubuntu]")

        if out_dev is not None:
            info = self._pa.get_device_info_by_index(out_dev)
            print(f"🔊 Saída de áudio configurada: [{out_dev}] {info['name']}")
        else:
            print("🔊 Saída de áudio configurada: [padrão PulseAudio/PipeWire/ALSA]")

        try:
            self._audio_stream = self._pa.open(
                rate=rec_cfg.sample_rate,
                channels=rec_cfg.channels,
                format=pyaudio.paInt16,
                input=True,
                frames_per_buffer=rec_cfg.chunk_size,
                input_device_index=in_dev,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Falha ao abrir microfone (device={in_dev}, {rec_cfg.sample_rate}Hz mono): {exc}. "
                "No Ubuntu, utilize o dispositivo 'default'/'pulse' (deixando input_device_index: null) "
                "para reamostragem automática para 16 kHz, ou liste os dispositivos com 'python -m app.BMO --list-devices'."
            ) from exc

    def run_wake_word_loop(self) -> None:
        """Loop contínuo de escuta por voz ativado pela palavra-chave 'Ei, BMO'."""
        from openwakeword.model import Model as OWWModel

        ww_path = self.config.get_wake_word_model_path()
        if not ww_path.exists():
            raise FileNotFoundError(f"Modelo de Wake-Word não encontrado em '{ww_path}'")

        print("⏳ Carregando detector OpenWakeWord ('Ei, BMO')...")
        self._oww_model = OWWModel(
            wakeword_models=[str(ww_path)],
            inference_framework=self.config.config.wake_word.inference_framework,
        )
        self._open_microphone_stream()

        ww_cfg = self.config.config.wake_word
        chunk_size = self.config.config.recording.chunk_size
        model_name = ww_path.stem
        preroll: Deque[bytes] = deque(maxlen=ww_cfg.preroll_chunks)

        print(f"\n✅ BMO pronto! Diga 'Ei, BMO' para conversar (threshold={ww_cfg.threshold}).")
        self.display.update("happy", "Pronto! Aguardando 'Ei, BMO'...", transient=False)

        while not self._is_shutting_down:
            audio_chunk = self._audio_stream.read(chunk_size, exception_on_overflow=False)
            preroll.append(audio_chunk)
            audio_array = np.frombuffer(audio_chunk, dtype=np.int16)

            prediction = self._oww_model.predict(audio_array)
            score = float(prediction.get(model_name, 0.0))
            print(f"\r\033[2K🎤 Escutando wake-word... confiança: {score:.2f}", end="", flush=True)

            if score > ww_cfg.threshold:
                print("\r\033[2K", end="", flush=True)
                initial_audio = extract_transition_audio(preroll, ww_cfg.transition_chunks)
                preroll.clear()
                self.conversation_cycle(initial_audio=initial_audio)
                self._oww_model.reset()
                print("\n✅ BMO voltando a escutar pela wake-word 'Ei, BMO'...")

    def run_push_to_talk_loop(self) -> None:
        """Modo de conversa por voz acionado ao pressionar Enter."""
        self._open_microphone_stream()
        rec_cfg = self.config.config.recording
        print("\n✅ Modo Push-to-Talk ativo! Pressione [ENTER] para falar ou digite 'sair' para encerrar.")
        self.display.update("happy", "Modo Push-to-Talk ativo", transient=False)

        while not self._is_shutting_down:
            cmd = input("\n👉 Pressione [ENTER] e fale com o BMO (ou 'sair'): ").strip().lower()
            if cmd in ("sair", "exit", "quit", "q"):
                break
            clear_audio_buffer(
                self._audio_stream,
                rate=rec_cfg.sample_rate,
                chunk=rec_cfg.chunk_size,
                clear_duration_ms=150,
            )
            self.conversation_cycle(initial_audio=None)

    def run_text_loop(self, speak: bool = False) -> None:
        """Modo de conversa interativa por texto no terminal (com síntese de voz opcional)."""
        print("\n✅ Modo Conversa Textual do BMO ativo! Digite 'sair' para encerrar ou '/limpar' para reiniciar memória.")
        self.display.update("happy", "Pronto para conversar!", transient=False)

        while not self._is_shutting_down:
            try:
                user_text = input("\n🧑 Você: ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in ("sair", "exit", "quit"):
                break
            if user_text.lower() in ("/limpar", "/reset"):
                self.agent.clear_memory()
                print("🧹 Memória da conversa reiniciada!")
                continue

            self.stream_reply_and_speak(user_text, speak=speak, play_audio=speak)

    def shutdown(self) -> None:
        """Fecha streams de áudio e libera os modelos carregados na memória."""
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        self.display.shutdown()
        print("\n🛑 Encerrando o BMO e liberando memória...")

        if self._audio_stream is not None:
            try:
                self._audio_stream.stop_stream()
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

        self._oww_model = None
        self.audio_manager.cleanup()
        self.agent.cleanup()
        print("✨ BMO finalizado com sucesso. Até a próxima aventura!")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BMO — Assistente Conversacional Offline (Ubuntu Linux)"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--ptt", action="store_true", help="Modo voz Push-to-Talk (pressione Enter para falar)")
    mode_group.add_argument("--text", action="store_true", help="Modo conversa interativa por texto no terminal")
    mode_group.add_argument("--once", type=str, metavar="PERGUNTA", help="Executa um único turno textual e encerra")
    mode_group.add_argument("--wav-in", type=str, metavar="ARQUIVO_WAV", help="Processa um arquivo WAV de entrada (STT -> LLM -> TTS)")
    mode_group.add_argument("--list-devices", action="store_true", help="Lista dispositivos de áudio detectados no Ubuntu e encerra")

    parser.add_argument("--speak", action="store_true", help="Sintetiza e reproduz voz também nos modos --text ou --once")
    parser.add_argument("--wav-out", type=str, metavar="SAIDA_WAV", help="Salva o áudio WAV sintetizado da resposta neste caminho")
    parser.add_argument("--no-play", action="store_true", help="Não reproduz o áudio nos alto-falantes (útil junto com --wav-out)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], help="Sobrescreve o dispositivo de inferência STT (auto, cpu, cuda)")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.device:
        os.environ["BMO_DEVICE"] = args.device

    if args.list_devices:
        devices = AudioManager.list_audio_devices()
        print("=== Dispositivos de Entrada (Microfones) ===")
        for d in devices["inputs"]:
            print(f"  [{d['index']}] {d['name']} ({d['default_sample_rate']} Hz, {d['max_input_channels']} ch)")
        print("\n=== Dispositivos de Saída (Alto-falantes / Sinks) ===")
        for d in devices["outputs"]:
            print(f"  [{d['index']}] {d['name']} ({d['default_sample_rate']} Hz, {d['max_output_channels']} ch)")
        return 0

    need_stt = not (args.text or args.once)
    need_vad = not (args.text or args.once or args.wav_in)
    need_tts = bool(args.speak or args.wav_out or args.ptt or args.wav_in or not (args.text or args.once))

    assistant = BMOAssistant(need_stt=need_stt, need_tts=need_tts, need_vad=need_vad)

    def _handle_signal(signum, frame):
        assistant.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if args.once:
            assistant.stream_reply_and_speak(
                args.once,
                speak=need_tts,
                output_wav=args.wav_out,
                play_audio=not args.no_play,
            )
            return 0

        if args.wav_in:
            audio_arr = AudioManager.load_wav_as_float32(args.wav_in)
            reply = assistant.process_audio_turn(
                audio_arr,
                output_wav=args.wav_out,
                play_audio=not args.no_play,
            )
            return 0 if reply else 1

        if args.text:
            assistant.run_text_loop(speak=args.speak)
            return 0

        if args.ptt:
            assistant.run_push_to_talk_loop()
            return 0

        assistant.run_wake_word_loop()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        assistant.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
