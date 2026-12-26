"""
Verifica (e baixa durante a instalação, caso ausentes) os modelos ONNX auxiliares
usados internamente pelo OpenWakeWord para extração de áudio offline.
"""

import os
import sysconfig
import urllib.request

MODELS_TO_VERIFY = {
    "melspectrogram.onnx": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
    "embedding_model.onnx": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
}


def verify_openwakeword_models(allow_download: bool = True) -> bool:
    """Garante que os extratores ONNX base estejam presentes na pasta do openwakeword."""
    site_packages = sysconfig.get_paths()["purelib"]
    target_dir = os.path.join(site_packages, "openwakeword", "resources", "models")
    os.makedirs(target_dir, exist_ok=True)

    all_ok = True
    for model_name, url in MODELS_TO_VERIFY.items():
        dest = os.path.join(target_dir, model_name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"   ✅ Recurso OpenWakeWord verificado: '{model_name}'")
            continue

        if not allow_download:
            print(f"   ❌ Recurso OpenWakeWord ausente em modo offline: '{dest}'")
            all_ok = False
            continue

        print(f"   ⬇️  Baixando recurso base OpenWakeWord '{model_name}'...")
        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [("User-agent", "BMO-Setup/1.0")]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, dest)
            print(f"   ✅ '{model_name}' salvo com sucesso.")
        except Exception as exc:
            print(f"   ❌ Falha ao obter '{model_name}': {exc}")
            all_ok = False

    return all_ok


if __name__ == "__main__":
    print("🔧 Verificando modelos base do OpenWakeWord...")
    ok = verify_openwakeword_models(allow_download=True)
    if not ok:
        raise SystemExit(1)
    print("✅ Ambiente OpenWakeWord pronto para operação offline.")
