import logging
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.package.package_importer import PackageImporter
from scipy import signal

from rvc_raiden import RaidenRVCConverter

logger = logging.getLogger("anime-tts")

SILERO_V4_URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"

_WORD_REPLACEMENTS = {
    "titanforge": "титан фордж",
    "titan forge": "титан фордж",
    "discord": "дискорд",
    "minecraft": "майнкрафт",
    "rpg": "эр пэ гэ",
    "neoforge": "нео фордж",
    "create": "криэйт",
    "pvp": "пэ вэ пэ",
    "lfg": "поиск группы",
    "ok": "окей",
    "gg": "гэгэ",
}

_LATIN_TO_CYR = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф",
    "g": "г", "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л",
    "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
    "y": "й", "z": "з",
}

_ONES = (
    "ноль", "один", "два", "три", "четыре", "пять",
    "шесть", "семь", "восемь", "девять", "десять",
    "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
_TENS = (
    "", "", "двадцать", "тридцать", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
)
_HUNDREDS = (
    "", "сто", "двести", "триста", "четырнадцать" if False else "четыреста",
    "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
)


def _num_to_words(n: int) -> str:
    if n < 0:
        return "минус " + _num_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[o]}" if o else "")
    if n < 1000:
        h, rem = divmod(n, 100)
        return _HUNDREDS[h] + (f" {_num_to_words(rem)}" if rem else "")
    return " ".join(_ONES[int(ch)] for ch in str(n))


def normalize_text_for_silero(text: str) -> str:
    """Готовит русский текст для Silero TTS (убирает латиницу, цифры и эмодзи)."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    for src, dst in _WORD_REPLACEMENTS.items():
        cleaned = re.sub(rf"\b{re.escape(src)}\b", dst, cleaned)

    cleaned = re.sub(r"\d+", lambda m: _num_to_words(int(m.group(0))), cleaned)
    cleaned = "".join(_LATIN_TO_CYR.get(ch, ch) for ch in cleaned)
    cleaned = re.sub(r"[^а-яё0-9\s.,!?\-:;+]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _phase_vocoder_stretch(audio: np.ndarray, rate: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    if abs(rate - 1.0) < 1e-3 or len(audio) < n_fft:
        return audio

    window = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(audio, (n_fft // 2, n_fft // 2))
    num_frames = 1 + (len(padded) - n_fft) // hop
    if num_frames < 2:
        return audio

    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    stft = np.fft.rfft(frames * window, axis=1)

    phase_adv = 2.0 * np.pi * hop * np.arange(stft.shape[1]) / n_fft
    time_steps = np.arange(0, num_frames - 1, rate)
    out_frames = np.zeros((len(time_steps), stft.shape[1]), dtype=np.complex64)

    phase_acc = np.angle(stft[0])
    for idx, step in enumerate(time_steps):
        i0 = int(step)
        frac = step - i0
        s0, s1 = stft[i0], stft[i0 + 1]
        mag = (1.0 - frac) * np.abs(s0) + frac * np.abs(s1)
        d_phase = np.angle(s1) - np.angle(s0) - phase_adv
        d_phase = d_phase - 2.0 * np.pi * np.round(d_phase / (2.0 * np.pi))
        phase_acc = phase_acc + phase_adv + d_phase
        out_frames[idx] = mag * np.exp(1j * phase_acc)

    inv_frames = np.fft.irfft(out_frames, n=n_fft, axis=1).real * window
    out_len = (len(time_steps) - 1) * hop + n_fft
    output = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)
    win_sq = window * window

    for idx in range(len(time_steps)):
        pos = idx * hop
        output[pos : pos + n_fft] += inv_frames[idx]
        win_sum[pos : pos + n_fft] += win_sq

    mask = win_sum > 1e-6
    output[mask] /= win_sum[mask]
    return output[n_fft // 2 : -n_fft // 2] if len(output) > n_fft else output


def pitch_shift_anime(audio: np.ndarray, semitones: float, sample_rate: int = 48000) -> np.ndarray:
    if abs(semitones) < 0.05 or len(audio) < 2048:
        return audio

    factor = 2.0 ** (semitones / 12.0)
    stretched = _phase_vocoder_stretch(audio.astype(np.float32), rate=1.0 / factor)
    shifted = np.asarray(signal.resample(stretched, len(audio)), dtype=np.float32)

    sos = signal.butter(2, 110.0, btype="highpass", fs=sample_rate, output="sos")
    shifted = np.asarray(signal.sosfilt(sos, shifted), dtype=np.float32)

    fade_len = min(int(0.01 * sample_rate), len(shifted) // 4)
    if fade_len > 0:
        shifted[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        shifted[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    peak = float(np.max(np.abs(shifted)))
    if peak > 0.01:
        shifted = shifted * (0.85 / peak)
    return shifted


class LocalAnimeTTS:
    """Локальный TTS на Silero v4 + RVC голос Райден Сёгун (DirectML + PyTorch)."""

    def __init__(
        self,
        models_dir: str | Path,
        speaker: str = "kseniya",
        sample_rate: int = 48000,
        pitch_semitones: float = 0.0,
        threads: int = 8,
        rvc_enabled: bool = True,
        rvc_pth_path: Optional[str | Path] = None,
        rvc_index_path: Optional[str | Path] = None,
        rvc_index_rate: float = 0.65,
        rvc_pitch: float = 2.0,
        rvc_use_dml: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.models_dir / "v4_ru.pt"
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.pitch_semitones = pitch_semitones
        self.rvc_pitch = rvc_pitch
        self.rvc: Optional[RaidenRVCConverter] = None
        self.last_timings: dict[str, float] = {}

        torch.set_num_threads(max(1, threads))
        self._ensure_model()
        logger.info("Загружаем Silero TTS v4 (%s)...", self.model_path)
        self.model = PackageImporter(str(self.model_path)).load_pickle("tts_models", "model")
        self.model.to(torch.device("cpu"))
        warm_wav = None
        for warm_text in (
            "привет! ну наконец-то ты зашёл.",
            "привет! ну наконец-то ты зашёл, погнали играть.",
        ):
            try:
                warm_t = self.model.apply_tts(
                    text=warm_text,
                    speaker=self.speaker,
                    sample_rate=self.sample_rate,
                    put_accent=True,
                    put_yo=True,
                )
                warm_wav = warm_t.cpu().numpy().astype(np.float32)
            except Exception:
                pass

        if rvc_enabled:
            rvc_dir = self.models_dir / "rvc"
            if rvc_pth_path:
                pth = Path(rvc_pth_path)
                idx = Path(rvc_index_path) if rvc_index_path else None
            else:
                pth = rvc_dir / "saya_ru" / "ru-saya" / "ru-saya-1000.pth"
                idx = Path(rvc_index_path) if rvc_index_path else None
            vec = rvc_dir / "vec-768-layer-12.onnx"
            rmvpe = rvc_dir / "rmvpe.onnx"
            if pth.exists() and vec.exists() and rmvpe.exists():
                self.rvc = RaidenRVCConverter(
                    pth,
                    vec,
                    rmvpe,
                    use_dml=rvc_use_dml,
                    index_path=idx if (idx and idx.exists()) else None,
                    index_rate=rvc_index_rate,
                )
                # Прогрев DirectML шейдеров при старте
                try:
                    dummy = warm_wav if (warm_wav is not None and len(warm_wav) > 0) else np.zeros(int(0.6 * self.sample_rate), dtype=np.float32)
                    self.rvc.convert(dummy, input_sr=self.sample_rate, output_sr=self.sample_rate)
                except Exception:
                    pass
            else:
                logger.warning("RVC-файлы не найдены в %s — используем только Silero.", rvc_dir)

        logger.info(
            "Голосовой движок готов! База: %s | RVC: %s (f0_shift=%+.1f)",
            self.speaker,
            self.rvc.pth_path.name if self.rvc else "выкл",
            self.rvc_pitch,
        )

    def _ensure_model(self) -> None:
        if self.model_path.exists() and self.model_path.stat().st_size > 10_000_000:
            return
        logger.info("Скачиваем Silero v4_ru.pt (~50 МБ) в %s...", self.model_path)
        urllib.request.urlretrieve(SILERO_V4_URL, str(self.model_path))

    def synthesize(self, text: str) -> np.ndarray:
        """Синтезирует речь через Silero + RVC в float32 [samples] с частотой self.sample_rate."""
        t_start = time.perf_counter()
        norm = normalize_text_for_silero(text)
        if not norm:
            return np.zeros(0, dtype=np.float32)

        parts = [norm] if len(norm) <= 260 else [p.strip() for p in re.split(r"(?<=[.!?])\s+", norm) if p.strip()]
        chunks: list[np.ndarray] = []

        t0 = time.perf_counter()
        for part in parts:
            if len(part) < 2:
                continue
            try:
                audio_t = self.model.apply_tts(
                    text=part,
                    speaker=self.speaker,
                    sample_rate=self.sample_rate,
                    put_accent=True,
                    put_yo=True,
                )
                wav = audio_t.cpu().numpy().astype(np.float32)
                chunks.append(wav)
                if len(parts) > 1:
                    chunks.append(np.zeros(int(0.08 * self.sample_rate), dtype=np.float32))
            except Exception as exc:
                logger.warning("Silero пропустил фрагмент '%s': %s", part, exc)
        t_silero = time.perf_counter() - t0

        if not chunks:
            return np.zeros(0, dtype=np.float32)

        full_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if self.rvc is not None:
            out = self.rvc.convert(
                full_wav,
                input_sr=self.sample_rate,
                f0_up_key=self.rvc_pitch,
                output_sr=self.sample_rate,
            )
            self.last_timings = {
                "silero": t_silero,
                "rvc": self.rvc.last_timings.get("total", 0.0),
                "total": time.perf_counter() - t_start,
            }
            return out

        if self.pitch_semitones != 0:
            full_wav = pitch_shift_anime(full_wav, self.pitch_semitones, self.sample_rate)
        self.last_timings = {
            "silero": t_silero,
            "rvc": 0.0,
            "total": time.perf_counter() - t_start,
        }
        return full_wav
