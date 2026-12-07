import logging
import os
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from scipy.io import wavfile

from tts_anime import LocalAnimeTTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


def _parse_bool(val: str, default: bool = False) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"} if val else default


def main() -> None:
    speaker = os.getenv("TTS_SPEAKER", "kseniya").strip()
    sr = int(os.getenv("TTS_SAMPLE_RATE", "48000"))
    rvc_enabled = _parse_bool(os.getenv("RVC_ENABLED", "false"))
    rvc_rel = os.getenv("RVC_MODEL_PATH", "").strip()
    rvc_pth = None
    if rvc_rel:
        configured_path = Path(rvc_rel)
        rvc_pth = configured_path if configured_path.is_absolute() else (BASE_DIR / configured_path)
    if rvc_enabled and rvc_pth is None:
        logger.warning("RVC_ENABLED задан без RVC_MODEL_PATH; RVC отключён.")
        rvc_enabled = False
    idx_rel = os.getenv("RVC_INDEX_PATH", "").strip()
    rvc_idx = (Path(idx_rel) if Path(idx_rel).is_absolute() else (BASE_DIR / idx_rel)) if idx_rel else None
    rvc_idx_rate = float(os.getenv("RVC_INDEX_RATE", "0.65"))
    rvc_pitch = float(os.getenv("RVC_PITCH", "2"))
    rvc_dml = _parse_bool(os.getenv("RVC_USE_DIRECTML", "true"))

    tts = LocalAnimeTTS(
        models_dir=BASE_DIR / "models",
        speaker=speaker,
        sample_rate=sr,
        rvc_enabled=rvc_enabled,
        rvc_pth_path=rvc_pth,
        rvc_index_path=rvc_idx,
        rvc_index_rate=rvc_idx_rate,
        rvc_pitch=rvc_pitch,
        rvc_use_dml=rvc_dml,
    )

    sample_text = "Привет! Это тестовая фраза для проверки синтеза речи."

    t0 = time.perf_counter()
    audio = tts.synthesize(sample_text)
    dt = time.perf_counter() - t0
    print(f"Синтез завершён за {dt:.2f} сек (длина: {len(audio) / sr:.2f} сек).")

    out_wav = BASE_DIR / "last_test.wav"
    wavfile.write(str(out_wav), sr, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))
    print(f"Сохранено в {out_wav} | Воспроизведение в наушники...")

    sd.play(audio, samplerate=sr)
    sd.wait()
    print("Готово! Параметры TTS и опционального RVC задаются в .env.")


if __name__ == "__main__":
    main()
