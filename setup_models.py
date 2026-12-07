"""Автоматическая загрузка всех необходимых локальных моделей для AnimeVoiceBot."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request
import zipfile

from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RVC_DIR = MODELS_DIR / "rvc"
SAYA_DIR = RVC_DIR / "saya_ru"
WHISPER_DIR = MODELS_DIR / "whisper"

SILERO_V4_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"


def download_all(whisper_model: str = "base") -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RVC_DIR.mkdir(parents=True, exist_ok=True)
    SAYA_DIR.mkdir(parents=True, exist_ok=True)
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Silero TTS v4 RU
    silero_path = MODELS_DIR / "v4_ru.pt"
    if silero_path.exists() and silero_path.stat().st_size > 10_000_000:
        print(f"[OK] Silero TTS уже скачан: {silero_path}")
    else:
        print(f"[1/4] Скачиваю Silero TTS v4 ({SILERO_V4_URL})...")
        urllib.request.urlretrieve(SILERO_V4_URL, str(silero_path))
        print(f"[OK] Silero сохранён: {silero_path}")

    # 2. ContentVec + RMVPE ONNX
    for fname in ("vec-768-layer-12.onnx", "rmvpe.onnx"):
        target = RVC_DIR / fname
        if target.exists() and target.stat().st_size > 10_000_000:
            print(f"[OK] {fname} уже на месте: {target}")
        else:
            print(f"[2/4] Скачиваю {fname} с HuggingFace (ozada/onnx_rvc)...")
            hf_hub_download("ozada/onnx_rvc", fname, local_dir=str(RVC_DIR))
            print(f"[OK] {fname} скачан.")

    # 3. Русская RVC модель голоса (ru-saya-1000)
    saya_pth = SAYA_DIR / "ru-saya" / "ru-saya-1000.pth"
    if saya_pth.exists() and saya_pth.stat().st_size > 10_000_000:
        print(f"[OK] Голос RVC уже распакован: {saya_pth}")
    else:
        print("[3/4] Скачиваю голос ru-saya-1000 с HuggingFace (fnx/RVCv2-RMVPE-ru-saya)...")
        zip_path = hf_hub_download("fnx/RVCv2-RMVPE-ru-saya", "ru-saya-1000.zip", local_dir=str(SAYA_DIR))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(SAYA_DIR)
        print(f"[OK] Распаковано в {SAYA_DIR}")

    # 4. Whisper STT
    print(f"[4/4] Проверяю/скачиваю faster-whisper ({whisper_model}) в {WHISPER_DIR}...")
    WhisperModel(whisper_model, device="cpu", compute_type="int8", download_root=str(WHISPER_DIR))
    print("[OK] Все модели готовы! При первом запуске ru-saya-1000.pth автоматически сконвертируется в ONNX (DirectML).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать модели для AnimeVoiceBot")
    parser.add_argument("--whisper", default="base", help="Модель faster-whisper (tiny / base / small)")
    args = parser.parse_args()
    download_all(whisper_model=args.whisper)


if __name__ == "__main__":
    main()
