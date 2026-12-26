"""
Exibição das expressões do BMO no terminal.

Atualiza a linha de status no próprio lugar (in-place) durante o processamento
para não poluir o histórico da conversa com várias linhas repetidas.
"""

import sys
from typing import Dict


BMO_FACES: Dict[str, str] = {
    "neutral": "[ ^ _ ^ ]",
    "happy": "[ ^ ▽ ^ ]",
    "listening": "[ o _ o ]",
    "thinking": "[ ◔ _ ◔ ]",
    "speaking": "[ ^ o ^ ]",
    "error": "[ > _ < ]",
    "sleeping": "[ - _ - ]",
}


class DisplayManager:
    """Controla a barra de status com os rostos ASCII do BMO no console."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.current_expression = "neutral"
        self._has_transient_line = False

    def clear_line(self) -> None:
        """Apaga a linha temporária de status antes de imprimir uma fala definitiva."""
        if self.enabled and self._has_transient_line:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            self._has_transient_line = False

    def update(self, expression: str = "neutral", message: str = "", transient: bool = True) -> str:
        """
        Atualiza o rosto/estado atual do BMO no terminal.
        Quando volta para 'neutral' sem mensagem, apenas limpa o status temporário.
        """
        self.current_expression = expression if expression in BMO_FACES else "neutral"
        face = BMO_FACES[self.current_expression]
        if not self.enabled:
            return face

        if self.current_expression == "neutral" and not message:
            self.clear_line()
            return face

        suffix = f" {message}" if message else ""
        text = f"📺 BMO {face}{suffix}"
        if transient:
            sys.stdout.write(f"\r\033[2K{text}")
            sys.stdout.flush()
            self._has_transient_line = True
        else:
            self.clear_line()
            print(text)
        return face

    def shutdown(self) -> None:
        """Limpa o status ativo no console ao encerrar o programa."""
        self.clear_line()
        self.current_expression = "sleeping"
