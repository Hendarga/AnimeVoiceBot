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


def _parse_bool(val: str, default: bool = True) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"} if val else default


def main() -> None:
    speaker = os.getenv("TTS_SPEAKER", "kseniya").strip()
    sr = int(os.getenv("TTS_SAMPLE_RATE", "48000"))
    rvc_enabled = _parse_bool(os.getenv("RVC_ENABLED", "true"))
    rvc_rel = os.getenv("RVC_MODEL_PATH", r"models\rvc\raiden_en\Voices\RaidenShogun\RaidenShogun.pth").strip()
    rvc_pth = Path(rvc_rel) if Path(rvc_rel).is_absolute() else (BASE_DIR / rvc_rel)
    idx_rel = os.getenv("RVC_INDEX_PATH", r"models\rvc\raiden_en\Voices\RaidenShogun\RaidenShogun.index").strip()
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

    sample_text = (
        "Привет. Наконец-то ты зашёл в голосовой канал. "
        "Пойдём на Титан Фордж, я уже жду тебя."
    )

    t0 = time.perf_counter()
    audio = tts.synthesize(sample_text)
    dt = time.perf_counter() - t0
    print(f"Сгенерировано английской моделью Райден за {dt:.2f} сек (длина: {len(audio) / sr:.2f} сек).")

    out_wav = BASE_DIR / "last_test.wav"
    wavfile.write(str(out_wav), sr, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))
    print(f"Сохранено в {out_wav} | Воспроизведение в наушники...")

    sd.play(audio, samplerate=sr)
    sd.wait()
    print("Готово! В .env можно подкрутить RVC_PITCH (1..4), RVC_INDEX_RATE (0.4..0.8) и TTS_SPEAKER (kseniya/baya).")


if __name__ == "__main__":
    main()
