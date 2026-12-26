"""
Cliente conversacional do BMO conectado ao servidor Ollama local.

Gerencia o envio de mensagens em streaming via HTTP local (/api/chat), o histórico
da conversa e a limpeza do texto gerado para leitura natural em voz alta.
"""

import ipaddress
import json
import re
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse
import requests

from config.config_manager import ConfigManager, LOCAL_HOSTNAMES, get_config
from bmo_core.agent.memory import ConversationMemory


def is_local_ollama_url(base_url: str) -> bool:
    """Confere se o endereço configurado aponta para localhost, rede local ou container interno."""
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().strip()
    if not host:
        return False
    if host in LOCAL_HOSTNAMES or "." not in host or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def clean_response_for_speech(text: str) -> str:
    """Remove marcações Markdown e blocos de código para não atrapalhar a pronúncia no TTS."""
    if not text:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"[*_`#~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_stream_token(token: str) -> str:
    """Limpa símbolos de formatação Markdown de cada trecho recebido via streaming sem perder espaços."""
    if not token:
        return ""
    return re.sub(r"[*_`#~]+", "", token)


def extract_ready_sentences(buffer: str, min_chars: int = 16) -> Tuple[List[str], str]:
    """
    Separa frases já finalizadas (com pontuação + espaço ou quebra de linha) para enviar
    ao TTS enquanto o restante da resposta ainda está sendo gerado.
    """
    if not buffer:
        return [], ""

    sentences: List[str] = []
    remaining = buffer
    boundary_re = re.compile(r"(?<=[.!?…;])\s+|\n+")

    while True:
        match = boundary_re.search(remaining)
        if not match:
            break
        candidate = clean_response_for_speech(remaining[:match.start()])
        if len(candidate) >= min_chars:
            sentences.append(candidate)
            remaining = remaining[match.end():]
        else:
            # Junta interjeições muito curtas (ex.: "Oi!") com a frase seguinte para soar natural
            next_match = boundary_re.search(remaining, match.end())
            if not next_match:
                break
            merged = clean_response_for_speech(remaining[:next_match.start()])
            if len(merged) >= min_chars:
                sentences.append(merged)
                remaining = remaining[next_match.end():]
            else:
                break

    return sentences, remaining


class BMOAgent:
    """Mantém a personalidade e o contexto de conversa do BMO usando um servidor Ollama local."""

    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = config_manager or get_config()
        llm_cfg = self.config.config.llm.local

        if not is_local_ollama_url(llm_cfg.base_url):
            raise ValueError(
                f"Endpoint LLM externo não permitido: '{llm_cfg.base_url}'. "
                "Use apenas um servidor Ollama local (ex.: http://localhost:11434)."
            )

        self.base_url = llm_cfg.base_url.rstrip("/")
        self.model = llm_cfg.model
        self.temperature = llm_cfg.temperature
        self.timeout = llm_cfg.timeout
        self.keep_alive = llm_cfg.keep_alive
        self.memory = ConversationMemory(max_turns=llm_cfg.max_history_turns)

        # Ignora variáveis HTTP_PROXY do sistema para não bloquear chamadas ao localhost
        self._http = requests.Session()
        self._http.trust_env = False

        print(f"🧠 Agente conversacional BMO inicializado (Ollama local: '{self.model}' @ {self.base_url})")

    def check_health(self) -> Dict[str, object]:
        """Verifica se o Ollama local está respondendo e se o modelo configurado já foi baixado."""
        try:
            resp = self._http.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_model = any(name == self.model or name == f"{self.model}:latest" for name in models)
            return {"reachable": True, "model_available": has_model, "installed_models": models}
        except Exception as exc:
            return {"reachable": False, "model_available": False, "installed_models": [], "error": str(exc)}

    def _build_messages(self, user_question: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.config.get_system_prompt()},
            *self.memory.get_messages(),
            {"role": "user", "content": user_question},
        ]

    def stream_run(self, user_question: str) -> Iterator[str]:
        """Gera a resposta do BMO em streaming token a token a partir do Ollama (/api/chat)."""
        prompt_text = (user_question or "").strip()
        if not prompt_text:
            yield self.config.prompts.errors["audio_empty"]
            return

        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt_text),
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature},
        }

        try:
            resp = self._http.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
                stream=True,
            )
            try:
                if resp.status_code == 404:
                    print(
                        f"❌ Modelo '{self.model}' não encontrado no Ollama local. "
                        f"Execute: ollama pull {self.model}"
                    )
                    yield self.config.prompts.errors["brain_error"]
                    return
                resp.raise_for_status()

                raw_parts: List[str] = []
                in_code_block = False

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line_str = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
                    line_str = line_str.strip()
                    if not line_str:
                        continue
                    chunk_data = json.loads(line_str)
                    delta = (chunk_data.get("message") or {}).get("content", "")
                    if delta:
                        raw_parts.append(delta)
                        if "```" in delta:
                            in_code_block = not in_code_block
                            delta = delta.replace("```", "")
                        if not in_code_block:
                            cleaned_delta = clean_stream_token(delta)
                            if cleaned_delta:
                                yield cleaned_delta
                    if chunk_data.get("done"):
                        break

                full_reply = clean_response_for_speech("".join(raw_parts))
                if not full_reply:
                    yield self.config.prompts.errors["agent_error"]
                    return

                self.memory.add_turn(prompt_text, full_reply)
            finally:
                resp.close()

        except requests.exceptions.ConnectionError:
            print(f"❌ Não foi possível conectar ao Ollama local em {self.base_url}.")
            yield self.config.prompts.errors["brain_error"]
        except Exception as exc:
            print(f"❌ ERRO ao consultar LLM local ({self.model}): {exc}")
            yield self.config.prompts.errors["agent_error"]

    def run(self, user_question: str) -> str:
        """Conveniência síncrona que consome o streaming completo e devolve o texto final."""
        return clean_response_for_speech("".join(self.stream_run(user_question)))

    def clear_memory(self) -> None:
        """Reinicia o histórico de conversa atual."""
        self.memory.clear()

    def unload_model(self) -> None:
        """Solicita ao Ollama a liberação imediata do modelo da RAM/VRAM (keep_alive=0)."""
        if not self.model:
            return
        try:
            print(f"🛑 Descarregando modelo LLM '{self.model}' do Ollama...")
            res = self._http.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "keep_alive": 0},
                timeout=5,
            )
            if res.status_code == 200:
                print(f"✅ Modelo Ollama '{self.model}' descarregado da memória.")
        except Exception as exc:
            print(f"⚠️  Aviso ao descarregar modelo Ollama: {exc}")

    def cleanup(self) -> None:
        """Descarrega o modelo no Ollama e encerra a sessão HTTP."""
        self.unload_model()
        try:
            self._http.close()
        except Exception:
            pass
