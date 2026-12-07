"""Загрузка локальных моделей с явным подтверждением условий и прав."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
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


def _confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in {"y", "yes", "д", "да"}
    except EOFError:
        return False


def _extract_zip_safely(zip_path: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Unsafe archive path: {member.filename}") from exc

            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def download_all(whisper_model: str = "base", include_unverified_rvc_model: bool = False) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RVC_DIR.mkdir(parents=True, exist_ok=True)
    SAYA_DIR.mkdir(parents=True, exist_ok=True)
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Silero TTS v4 RU
    silero_path = MODELS_DIR / "v4_ru.pt"
    if silero_path.exists() and silero_path.stat().st_size > 10_000_000:
        print(f"[OK] Silero TTS уже скачан: {silero_path}")
    else:
        print(
            "Лицензия модели Silero TTS v4 RU: CC BY-NC 4.0 "
            "(атрибуция обязательна, коммерческое использование не разрешено этой лицензией)."
        )
        if not _confirm("Подтверждаете, что ознакомились с условиями и имеете право скачать и использовать модель?"):
            raise SystemExit("Загрузка Silero TTS отменена; без этой модели синтез речи недоступен.")
        print(f"[1/4] Скачиваю Silero TTS v4 ({SILERO_V4_URL})...")
        urllib.request.urlretrieve(SILERO_V4_URL, str(silero_path))
        print(f"[OK] Silero сохранён: {silero_path}")

    # 2. Optional RVC assets
    saya_pth = SAYA_DIR / "ru-saya" / "ru-saya-1000.pth"
    include_rvc_assets = False
    if not include_unverified_rvc_model:
        print(
            "[ПРОПУСК] RVC assets не загружаются по умолчанию. "
            "Чтобы запросить загрузку, используйте --include-unverified-rvc-model."
        )
    else:
        print(
            "Предупреждение: у RVC ru-saya-1000 не указана лицензия; у репозитория "
            "ContentVec/RMVPE MIT, но карточка модели пустая."
        )
        include_rvc_assets = _confirm(
            "Подтверждаете, что проверили права на все эти веса и хотите загрузить RVC assets?"
        )
        if not include_rvc_assets:
            print("[ПРОПУСК] RVC assets не загружены.")

    if include_rvc_assets:
        # 2a. ContentVec + RMVPE ONNX
        for fname in ("vec-768-layer-12.onnx", "rmvpe.onnx"):
            target = RVC_DIR / fname
            if target.exists() and target.stat().st_size > 10_000_000:
                print(f"[OK] {fname} уже на месте: {target}")
            else:
                print(f"[2/4] Скачиваю {fname} с HuggingFace (ozada/onnx_rvc)...")
                hf_hub_download("ozada/onnx_rvc", fname, local_dir=str(RVC_DIR))
                print(f"[OK] {fname} скачан.")

        # 2b. RVC voice model; the user explicitly confirmed the permissions above.
        if saya_pth.exists() and saya_pth.stat().st_size > 10_000_000:
            print(f"[OK] Голос RVC уже распакован: {saya_pth}")
        else:
            print("[3/4] Скачиваю голос ru-saya-1000 с HuggingFace (fnx/RVCv2-RMVPE-ru-saya)...")
            zip_path = hf_hub_download("fnx/RVCv2-RMVPE-ru-saya", "ru-saya-1000.zip", local_dir=str(SAYA_DIR))
            _extract_zip_safely(Path(zip_path), SAYA_DIR)
            print(f"[OK] Распаковано в {SAYA_DIR}")

    # 4. Whisper STT
    print(f"[4/4] Проверяю/скачиваю faster-whisper ({whisper_model}) в {WHISPER_DIR}...")
    WhisperModel(whisper_model, device="cpu", compute_type="int8", download_root=str(WHISPER_DIR))
    if include_rvc_assets and saya_pth.exists() and saya_pth.stat().st_size > 10_000_000:
        print("[OK] Модели готовы. RVC-модель будет сконвертирована в ONNX при запуске (если включён RVC).")
    else:
        print("[OK] Базовые модели готовы; RVC не настроен, используется Silero TTS без конвертации голоса.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать модели для AnimeVoiceBot")
    parser.add_argument("--whisper", default="base", help="Модель faster-whisper (tiny / base / small)")
    parser.add_argument(
        "--include-unverified-rvc-model",
        action="store_true",
        help="Запросить подтверждение перед загрузкой RVC-модели без указанной лицензии",
    )
    args = parser.parse_args()
    download_all(
        whisper_model=args.whisper,
        include_unverified_rvc_model=args.include_unverified_rvc_model,
    )


if __name__ == "__main__":
    main()
