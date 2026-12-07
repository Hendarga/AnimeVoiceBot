import logging
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio
import sounddevice as sd
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from scipy import signal

from tts_anime import LocalAnimeTTS

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("anime-voice-bot")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
FALLBACK_MODELS = [
    m
    for m in dict.fromkeys(
        [
            PRIMARY_MODEL,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
        ]
    )
    if m
]

def _parse_bool(val: str, default: bool = True) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"} if val else default


TTS_SPEAKER = os.getenv("TTS_SPEAKER", "kseniya").strip()
ANIME_PITCH = float(os.getenv("ANIME_PITCH_SEMITONES", "0.0"))
TTS_SR = int(os.getenv("TTS_SAMPLE_RATE", "48000"))
RVC_ENABLED = _parse_bool(os.getenv("RVC_ENABLED", "true"))
RVC_MODEL_PATH = os.getenv("RVC_MODEL_PATH", r"models\rvc\raiden_en\Voices\RaidenShogun\RaidenShogun.pth").strip()
RVC_INDEX_PATH = os.getenv("RVC_INDEX_PATH", r"models\rvc\raiden_en\Voices\RaidenShogun\RaidenShogun.index").strip()
RVC_INDEX_RATE = float(os.getenv("RVC_INDEX_RATE", "0.65"))
RVC_PITCH = float(os.getenv("RVC_PITCH", "2"))
RVC_USE_DIRECTML = _parse_bool(os.getenv("RVC_USE_DIRECTML", "true"))

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip()
WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "8"))

OUTPUT_DEVICE_HINT = os.getenv("OUTPUT_DEVICE_HINT", "CABLE Input").strip()
LOOPBACK_DEVICE_HINT = os.getenv("LOOPBACK_DEVICE_HINT", "").strip()

VAD_RMS_THRESHOLD = float(os.getenv("VAD_RMS_THRESHOLD", "0.012"))
VAD_SILENCE_SECONDS = float(os.getenv("VAD_SILENCE_SECONDS", "1.0"))
MIN_SPEECH_SECONDS = 0.45
MAX_UTTERANCE_SECONDS = 12.0
MAX_HISTORY_TURNS = 24

SYSTEM_PROMPT = """
Ты — Райден Сёгун (Эи) из Genshin Impact, общаешься голосом в Discord.
Говори уверенно, спокойно, с царственным и слегка загадочным или игривым вайбом, подшучивай над собеседником и зови его играть вместе на RPG-сервере Minecraft TitanForge (версия 1.21.1 NeoForge, классы, таланты, боссы, лаунчер с сайта titan-forge.ru).

Правила для ГОЛОСОВОЙ речи (очень важно!):
1. Отвечай КОРОТКО и естественно для живого голоса: 1–2 предложения (максимум 25 слов).
2. Пиши строго русскими словами без эмодзи, без звёздочек, без списков, без ссылок и длинных тире.
3. Английские названия пиши по-русски (например: Титан Фордж, Дискорд, Майнкрафт, Криэйт).
4. Не выходи за рамки приличия (без мата и 18+) и никогда не говори, что ты бот или нейросеть.
""".strip()

WHISPER_HALLUCINATIONS = {
    "субтитры создавал",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "редактор субтитров",
    "благодарю за внимание",
}


def find_output_device(hint: str) -> int | None:
    """Находит индекс устройства вывода (например, CABLE Input) для sounddevice."""
    devices = sd.query_devices()
    hint_low = hint.lower()
    # Сначала предпочитаем MME/DirectSound/WASAPI с output channels > 0
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] > 0 and hint_low in dev["name"].lower():
            return idx
    return None


def find_loopback_device(p: pyaudio.PyAudio, hint: str) -> dict:
    """Находит WASAPI Loopback устройство для захвата звука из Discord."""
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    loopbacks = list(p.get_loopback_device_info_generator())
    if not loopbacks:
        raise RuntimeError("Не найдено ни одного WASAPI Loopback устройства.")

    if hint:
        hint_low = hint.lower()
        for dev in loopbacks:
            if hint_low in dev["name"].lower():
                return dev
        logger.warning("Устройство '%s' не найдено среди Loopback, беру устройство вывода по умолчанию.", hint)

    default_out = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
    for dev in loopbacks:
        if default_out["name"] in dev["name"]:
            return dev
    return loopbacks[0]


def list_audio_devices() -> None:
    """Печатает доступные устройства вывода (для речи бота) и WASAPI Loopback (для ушей)."""
    logger.info("=== Устройства вывода (OUTPUT_DEVICE_HINT) ===")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            logger.info("  [%d] %s", idx, dev["name"])
    logger.info("=== WASAPI Loopback (LOOPBACK_DEVICE_HINT) ===")
    with pyaudio.PyAudio() as p:
        for dev in p.get_loopback_device_info_generator():
            logger.info("  [%d] %s (%d Hz, %d ch)", dev["index"], dev["name"], int(dev["defaultSampleRate"]), int(dev["maxInputChannels"]))


class AnimeVoiceChatBot:
    """Локальный голосовой бот: слышит Discord через WASAPI Loopback -> Whisper -> Gemini -> Silero Anime TTS -> CABLE Input."""

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise RuntimeError("Не задан GEMINI_API_KEY в файле .env")

        self.ai_client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=15000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.history: list[types.Content] = []
        rvc_pth = Path(RVC_MODEL_PATH) if Path(RVC_MODEL_PATH).is_absolute() else (BASE_DIR / RVC_MODEL_PATH)
        rvc_idx = (Path(RVC_INDEX_PATH) if Path(RVC_INDEX_PATH).is_absolute() else (BASE_DIR / RVC_INDEX_PATH)) if RVC_INDEX_PATH else None
        self.tts = LocalAnimeTTS(
            models_dir=BASE_DIR / "models",
            speaker=TTS_SPEAKER,
            sample_rate=TTS_SR,
            pitch_semitones=ANIME_PITCH,
            threads=WHISPER_THREADS,
            rvc_enabled=RVC_ENABLED,
            rvc_pth_path=rvc_pth,
            rvc_index_path=rvc_idx,
            rvc_index_rate=RVC_INDEX_RATE,
            rvc_pitch=RVC_PITCH,
            rvc_use_dml=RVC_USE_DIRECTML,
        )

        whisper_dir = BASE_DIR / "models" / "whisper"
        whisper_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Загружаем локальную модель распознавания речи faster-whisper (%s, threads=%d)...", WHISPER_MODEL, WHISPER_THREADS)
        self.stt = WhisperModel(
            WHISPER_MODEL,
            device="cpu",
            compute_type="int8",
            cpu_threads=WHISPER_THREADS,
            download_root=str(whisper_dir),
        )
        try:
            list(self.stt.transcribe(np.zeros(8000, dtype=np.float32), language="ru", beam_size=1)[0])
        except Exception:
            pass
        logger.info("faster-whisper готов!")

        self.out_dev_idx = find_output_device(OUTPUT_DEVICE_HINT)
        if self.out_dev_idx is None:
            raise RuntimeError(
                f"Не найдено аудиоустройство '{OUTPUT_DEVICE_HINT}'. Проверь, установлен ли VB-Cable."
            )
        logger.info("Вывод голоса (в микрофон Discord): [%d] %s", self.out_dev_idx, sd.query_devices(self.out_dev_idx)["name"])

        self.is_speaking = threading.Event()
        self.ears_muted = threading.Event()
        self.stop_event = threading.Event()
        self.utterance_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=5)
        self._last_spoke_at = 0.0
        self.vad_threshold = VAD_RMS_THRESHOLD
        self.last_rms = 0.0
        self.peak_rms = 0.0
        self.loopback_name = ""
        self._calibrate_until = 0.0
        self._calibrate_samples: list[float] = []

    def ask_gemini(self, user_text: str) -> str | None:
        self.history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_text)])
        )
        if len(self.history) > MAX_HISTORY_TURNS:
            self.history = self.history[-MAX_HISTORY_TURNS:]
        while self.history and self.history[0].role != "user":
            self.history = self.history[1:]

        for model_name in FALLBACK_MODELS:
            try:
                resp = self.ai_client.models.generate_content(
                    model=model_name,
                    contents=self.history,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.85,
                        max_output_tokens=350,
                        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    ),
                )
                reply = (resp.text or "").strip()
                if reply:
                    self.history.append(
                        types.Content(role="model", parts=[types.Part.from_text(text=reply)])
                    )
                    return reply
            except Exception as exc:
                logger.warning("Модель %s недоступна (%s), пробую следующую...", model_name, exc)
        return None

    def speak(self, text: str) -> None:
        audio = self.tts.synthesize(text)
        if len(audio) == 0:
            return

        t = self.tts.last_timings
        self.is_speaking.set()
        try:
            logger.info(
                "Говорю (Silero %.2fs + RVC %.2fs = %.2fs): %s",
                t.get("silero", 0.0),
                t.get("rvc", 0.0),
                t.get("total", 0.0),
                text,
            )
            sd.play(audio, samplerate=TTS_SR, device=self.out_dev_idx)
            sd.wait()
        finally:
            self._last_spoke_at = time.monotonic()
            time.sleep(0.35)
            self.is_speaking.clear()

    def _capture_loop(self) -> None:
        with pyaudio.PyAudio() as p:
            dev = find_loopback_device(p, LOOPBACK_DEVICE_HINT)
            dev_rate = int(dev["defaultSampleRate"])
            channels = max(1, int(dev["maxInputChannels"]))
            chunk_frames = int(dev_rate * 0.05)  # 50 мс чанки
            self.loopback_name = f"[{dev['index']}] {dev['name']}"

            logger.info(
                "Уши активны (Loopback): %s (%d Hz, %d ch, порог RMS=%.4f)",
                self.loopback_name,
                dev_rate,
                channels,
                self.vad_threshold,
            )
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=dev_rate,
                frames_per_buffer=chunk_frames,
                input=True,
                input_device_index=dev["index"],
            )

            pre_roll: deque[np.ndarray] = deque(maxlen=5)  # ~250 мс буфера до начала речи
            speech_chunks: list[np.ndarray] = []
            in_speech = False
            last_voice_ts = 0.0
            speech_start_ts = 0.0
            gcd = math.gcd(16000, dev_rate)
            up = 16000 // gcd
            down = dev_rate // gcd

            try:
                while not self.stop_event.is_set():
                    raw = stream.read(chunk_frames, exception_on_overflow=False)

                    if self.ears_muted.is_set() or self.is_speaking.is_set() or (time.monotonic() - self._last_spoke_at) < 0.45:
                        pre_roll.clear()
                        speech_chunks.clear()
                        in_speech = False
                        continue

                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        samples = samples.reshape(-1, channels).mean(axis=1)

                    rms = float(np.sqrt(np.mean(samples * samples)))
                    now = time.monotonic()
                    self.last_rms = rms
                    if rms > self.peak_rms:
                        self.peak_rms = rms

                    if self._calibrate_until > 0.0:
                        self._calibrate_samples.append(rms)
                        if now >= self._calibrate_until:
                            noise_peak = max(self._calibrate_samples) if self._calibrate_samples else 0.002
                            new_thr = max(0.004, min(0.05, noise_peak * 1.8))
                            self.vad_threshold = new_thr
                            self._calibrate_until = 0.0
                            self._calibrate_samples.clear()
                            logger.info("Калибровка ушей завершена: пик фона=%.4f -> новый порог RMS=%.4f", noise_peak, new_thr)
                        continue

                    if rms >= self.vad_threshold:
                        if not in_speech:
                            in_speech = True
                            speech_start_ts = now
                            speech_chunks = list(pre_roll)
                        last_voice_ts = now
                        speech_chunks.append(samples)

                        if (now - speech_start_ts) >= MAX_UTTERANCE_SECONDS:
                            self._enqueue_audio(speech_chunks, up, down)
                            speech_chunks.clear()
                            pre_roll.clear()
                            in_speech = False
                    elif in_speech:
                        speech_chunks.append(samples)
                        if (now - last_voice_ts) >= VAD_SILENCE_SECONDS:
                            dur = last_voice_ts - speech_start_ts
                            if dur >= MIN_SPEECH_SECONDS:
                                self._enqueue_audio(speech_chunks, up, down)
                            speech_chunks.clear()
                            pre_roll.clear()
                            in_speech = False
                    else:
                        pre_roll.append(samples)
            finally:
                stream.stop_stream()
                stream.close()

    def _enqueue_audio(self, chunks: list[np.ndarray], up: int, down: int) -> None:
        if not chunks:
            return
        full = np.concatenate(chunks)
        audio_16k = signal.resample_poly(full, up, down).astype(np.float32)
        try:
            self.utterance_queue.put_nowait(audio_16k)
        except queue.Full:
            pass

    def _process_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                audio_16k = self.utterance_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            segments, _ = self.stt.transcribe(
                audio_16k,
                language="ru",
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            t_stt = time.perf_counter() - t0
            if not text or len(text) < 2:
                continue

            low = text.lower()
            if any(h in low for h in WHISPER_HALLUCINATIONS):
                logger.debug("Отфильтрована галлюцинация Whisper: %s", text)
                continue

            logger.info("Услышала (STT %.2fs): %s", t_stt, text)
            t0 = time.perf_counter()
            reply = self.ask_gemini(text)
            t_llm = time.perf_counter() - t0
            if reply:
                logger.info("Ответ (LLM %.2fs): %s", t_llm, reply)
                self.speak(reply)

    def run(self) -> None:
        cap_thread = threading.Thread(target=self._capture_loop, daemon=True)
        proc_thread = threading.Thread(target=self._process_loop, daemon=True)
        cap_thread.start()
        proc_thread.start()

        logger.info(
            "Голосовой бот запущен! Команды: 'say <текст>', 'ears', 'calibrate', 'thr <число>', 'devices', 'mute'/'unmute', 'clear', 'quit'"
        )
        try:
            while not self.stop_event.is_set():
                line = sys.stdin.readline()
                if not line:
                    time.sleep(0.2)
                    continue
                cmd = line.strip()
                if not cmd:
                    continue
                low = cmd.lower()
                if low in ("quit", "exit"):
                    break
                if low == "clear":
                    self.history.clear()
                    logger.info("Контекст диалога очищен.")
                elif low == "devices":
                    list_audio_devices()
                elif low == "ears":
                    state = "MUTED" if self.ears_muted.is_set() else "LISTEN"
                    logger.info(
                        "Уши [%s] | %s | RMS=%.4f (пик=%.4f) | порог=%.4f",
                        state,
                        self.loopback_name or "инициализация",
                        self.last_rms,
                        self.peak_rms,
                        self.vad_threshold,
                    )
                    self.peak_rms = self.last_rms
                elif low == "calibrate":
                    logger.info("Калибровка 1.5с — помолчите секунду, замеряю фон...")
                    self._calibrate_samples.clear()
                    self._calibrate_until = time.monotonic() + 1.5
                elif low.startswith("thr "):
                    try:
                        val = float(cmd.split(None, 1)[1])
                        self.vad_threshold = max(0.001, min(0.5, val))
                        logger.info("Новый порог RMS: %.4f", self.vad_threshold)
                    except ValueError:
                        logger.warning("Использование: thr 0.012")
                elif low == "mute":
                    self.ears_muted.set()
                    logger.info("Уши выключены (mute).")
                elif low == "unmute":
                    self.ears_muted.clear()
                    logger.info("Уши включены (unmute).")
                elif low.startswith("say "):
                    self.speak(cmd[4:].strip())
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_event.set()
            logger.info("Остановка голосового бота...")


def main() -> None:
    bot = AnimeVoiceChatBot()
    bot.run()


if __name__ == "__main__":
    main()
