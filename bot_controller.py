"""Experimental voice assistant controller with optional Discord, audio, and admin integrations."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any, Callable, Optional

import discord
from discord.voice_state import VoiceConnectionState
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

from discord_voice_rx import DiscordVoiceReceiver, NumpyPCMAudioSource, ensure_opus_loaded
from streaming_ears import EarConfig, StreamingEars, UtteranceItem
from tts_anime import LocalAnimeTTS

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "runtime_config.json"

load_dotenv(BASE_DIR / ".env", override=True)

logger = logging.getLogger("bot-controller")

HALLUCINATIONS = {
    "субтитры создавал",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "редактор субтитров",
    "благодарю за внимание",
}

JOIN_INTENT_RE = re.compile(
    r"(как\s+зайти|куда\s+зайти|как\s+подключ|как\s+попасть|"
    r"(кинь|скинь|дай|отправь).{0,20}(ссылк|инвайт|дс|дискорд|серв|айпи|ip)|"
    r"где\s+(скачать|лаунчер|найти))",
    re.IGNORECASE,
)

PERSONA_PRESETS: dict[str, dict[str, str]] = {
    "anime_girl": {
        "label": "Дружелюбная аниме-персона",
        "prompt": (
            "Ты — дружелюбная вымышленная аниме-персона, которая общается по-русски в голосовом канале. "
            "Отвечай естественно, доброжелательно и по теме разговора. Не выдавай себя за реального человека "
            "или представителя какой-либо компании, игры либо сервера."
        ),
    },
    "raiden": {
        "label": "Спокойная фэнтези-персона",
        "prompt": (
            "Ты — спокойная вымышленная фэнтези-персона, которая общается по-русски в голосовом канале. "
            "Говори уверенно и доброжелательно, не выдавай себя за реального человека или существующего персонажа "
            "и не заявляй о связи с какой-либо компанией, игрой либо сервером."
        ),
    },
}

DEFAULT_SPEECH_RULES = """
Правила ЖИВОЙ ГОЛОСОВОЙ речи (строго соблюдай):
1. Отвечай коротко и естественно: 1-2 предложения (максимум 25 слов), как реальный человек в голосовом чате.
2. Пиши строго русскими словами, без эмодзи, без звёздочек, без списков, без markdown и длинных тире.
3. Английские названия произноси понятно, не имитируя конкретный бренд или персонажа.
4. Не утверждай, что являешься человеком; по прямому вопросу честно сообщи, что ты ИИ-ассистент.
5. Если твою прошлую реплику пометили как перебитую, выслушай собеседника и ответь по новой теме.
6. Не отправляй личные сообщения и ссылки без явного запроса пользователя и включённой настройки автоответа.
""".strip()


@dataclass
class RuntimeConfig:
    target_channel_id: str = ""
    invite_link: str = ""
    persona_mode: str = "anime_girl"
    custom_prompt: str = PERSONA_PRESETS["anime_girl"]["prompt"]
    auto_join_vc: bool = False
    reply_vc_text_chat: bool = True
    promo_enabled: bool = False
    promo_interval_sec: int = 180
    greet_on_join: bool = False
    auto_dm_invite: bool = False
    dm_cooldown_hours: int = 24
    rvc_pitch: float = 0.0
    tts_speaker: str = "kseniya"
    vad_rms_threshold: float = 0.008
    vad_speech_prob: float = 0.45
    end_pause_sec: float = 1.05
    min_speech_sec: float = 0.35
    barge_in_enabled: bool = True
    barge_in_rms: float = 0.015
    barge_in_ms: int = 160
    ears_muted: bool = False
    speak_muted: bool = False

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "RuntimeConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception as exc:
            logger.warning("Ошибка чтения %s (%s), сброс на значения по умолчанию.", path.name, exc)
            return cls()


class RingLogHandler(logging.Handler):
    """Captures logs for live streaming to the Web Admin Panel."""

    def __init__(self, target_deque: deque[dict[str, Any]]) -> None:
        super().__init__()
        self._buf = target_deque

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._buf.append(
                {
                    "ts": time.strftime("%H:%M:%S", time.localtime(record.created)),
                    "level": record.levelname,
                    "logger": record.name,
                    "msg": self.format(record),
                }
            )
        except Exception:
            pass


class ObservableVoiceClient(discord.VoiceClient):
    """VoiceClient subclass that attaches websocket hook before initial handshake."""

    def __init__(
        self,
        client: discord.Client,
        channel: discord.abc.Connectable,
        ws_hook: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._ws_hook = ws_hook
        super().__init__(client, channel)

    def create_connection_state(self) -> VoiceConnectionState:
        return VoiceConnectionState(self, hook=self._ws_hook)


class BotController:
    """Unified orchestrator bridging Discord Selfbot, StreamingEars, Whisper, Gemini, RVC TTS, and Admin UI."""

    def __init__(self) -> None:
        self.cfg = RuntimeConfig.load()
        self.user_token = os.getenv("USER_TOKEN", "").strip()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        primary_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        fallback_models = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
        self.fallback_models = list(dict.fromkeys([m for m in [primary_model, *fallback_models] if m]))

        # Logs & Events for Admin UI
        self.logs: deque[dict[str, Any]] = deque(maxlen=350)
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.dm_sent_ledger: dict[str, dict[str, Any]] = {}
        self.dm_timestamps: dict[int, float] = {}
        self._greeted_at: dict[int, float] = {}
        self._last_latencies: dict[str, float] = {"stt": 0.0, "llm": 0.0, "silero": 0.0, "rvc": 0.0, "tts_total": 0.0}

        log_handler = RingLogHandler(self.logs)
        log_handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        if not any(isinstance(h, RingLogHandler) for h in root_logger.handlers):
            root_logger.addHandler(log_handler)

        # Runtime state
        self.models_ready = False
        self.models_status = "Инициализация моделей..."
        self.bot_running = False
        self.bot_state = "Остановлен"  # Инициализация / Подключаюсь / Слушаю / Думаю / Говорю / Перебита
        self.discord_user_name: Optional[str] = None
        self.discord_user_id: Optional[int] = None
        self.guild_name: Optional[str] = None
        self.channel_name: Optional[str] = None
        self.current_channel_id: Optional[int] = None
        self.vc_connected = False
        self.vc_members: list[dict[str, Any]] = []
        self._manual_leave = False

        self.tts: Optional[LocalAnimeTTS] = None
        self.stt: Optional[WhisperModel] = None
        self.ai_client: Optional[genai.Client] = None
        self.ears = StreamingEars(
            is_bot_speaking=self.is_speaking,
            on_barge_in=self._on_barge_in,
            config=self._build_ear_config(),
        )

        self.history: list[types.Content] = []
        self._history_lock = threading.Lock()
        self._utterance_epoch = 0
        self._speaking_flag = threading.Event()
        self._active_source: Optional[NumpyPCMAudioSource] = None
        self._active_vc: Optional[discord.VoiceClient] = None
        self._active_receiver: Optional[DiscordVoiceReceiver] = None
        self._discord_client: Optional[discord.Client] = None
        self._discord_loop: Optional[asyncio.AbstractEventLoop] = None
        self._discord_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_activity_ts = time.monotonic()
        self._last_promo_ts = 0.0

        # Background workers
        self._init_thread = threading.Thread(target=self._init_models_worker, daemon=True, name="models-loader")
        self._init_thread.start()

    def _build_ear_config(self) -> EarConfig:
        return EarConfig(
            vad_rms_threshold=self.cfg.vad_rms_threshold,
            vad_speech_prob=self.cfg.vad_speech_prob,
            end_pause_sec=self.cfg.end_pause_sec,
            min_speech_sec=self.cfg.min_speech_sec,
            barge_in_enabled=self.cfg.barge_in_enabled,
            barge_in_rms=self.cfg.barge_in_rms,
            barge_in_ms=self.cfg.barge_in_ms,
            muted=self.cfg.ears_muted,
        )

    def push_event(self, kind: str, author: str, text: str, meta: Optional[dict[str, Any]] = None) -> None:
        self.events.append(
            {
                "id": f"{time.time():.3f}-{random.randint(100,999)}",
                "ts": time.strftime("%H:%M:%S"),
                "kind": kind,  # voice_in / chat_in / voice_out / dm_sent / barge_in / promo / system
                "author": author,
                "text": text,
                "meta": meta or {},
            }
        )

    def _init_models_worker(self) -> None:
        try:
            ensure_opus_loaded()
            if self.gemini_api_key:
                self.ai_client = genai.Client(
                    api_key=self.gemini_api_key,
                    http_options=types.HttpOptions(timeout=15000, retry_options=types.HttpRetryOptions(attempts=1)),
                )

            self.models_status = "Загружаю Silero + RVC ONNX DirectML..."
            rvc_model_rel = os.getenv("RVC_MODEL_PATH", "").strip()
            rvc_enabled = os.getenv("RVC_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
            rvc_pth = None
            if rvc_model_rel:
                configured_path = Path(rvc_model_rel)
                rvc_pth = configured_path if configured_path.is_absolute() else (BASE_DIR / configured_path)
            elif rvc_enabled:
                logger.warning("RVC_ENABLED задан без RVC_MODEL_PATH; RVC отключён.")
                rvc_enabled = False
            threads = int(os.getenv("WHISPER_THREADS", "8"))

            self.tts = LocalAnimeTTS(
                models_dir=BASE_DIR / "models",
                speaker=self.cfg.tts_speaker,
                sample_rate=48000,
                threads=threads,
                rvc_enabled=rvc_enabled,
                rvc_pth_path=rvc_pth,
                rvc_index_path=None,
                rvc_index_rate=0.0,
                rvc_pitch=self.cfg.rvc_pitch,
                rvc_use_dml=True,
            )

            self.models_status = "Загружаю и прогреваю Whisper (base)..."
            whisper_dir = BASE_DIR / "models" / "whisper"
            whisper_dir.mkdir(parents=True, exist_ok=True)
            w_model = os.getenv("WHISPER_MODEL", "base").strip()
            self.stt = WhisperModel(
                w_model,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                download_root=str(whisper_dir),
            )
            import numpy as np

            list(self.stt.transcribe(np.zeros(8000, dtype=np.float32), language="ru", beam_size=1)[0])

            self.models_ready = True
            self.models_status = "Все локальные модели готовы (GPU DirectML + Whisper)"
            logger.info("Модели TTS/RVC/Whisper полностью готовы!")
            self.push_event("system", "Система", "Модели голоса (DirectML) и ушей (Whisper + Silero VAD) готовы.")

            # Start audio processing and promo threads
            threading.Thread(target=self._speech_consumer_loop, daemon=True, name="speech-consumer").start()
            threading.Thread(target=self._promo_loop, daemon=True, name="promo-loop").start()

            if self.cfg.auto_join_vc and self.user_token:
                self.start_discord()
        except Exception as exc:
            self.models_status = f"Ошибка загрузки моделей: {exc}"
            logger.exception("Ошибка инициализации моделей: %s", exc)
            self.push_event("system", "Ошибка", str(exc))

    def is_speaking(self) -> bool:
        if self._speaking_flag.is_set():
            return True
        vc = self._active_vc
        return bool(vc is not None and vc.is_connected() and vc.is_playing())

    def get_active_system_prompt(self) -> str:
        if self.cfg.persona_mode == "custom":
            base = self.cfg.custom_prompt.strip() or PERSONA_PRESETS["anime_girl"]["prompt"]
        else:
            base = PERSONA_PRESETS.get(self.cfg.persona_mode, PERSONA_PRESETS["anime_girl"])["prompt"]
        return f"{base}\n\n{DEFAULT_SPEECH_RULES}".strip()

    def update_config(self, patch: dict[str, Any]) -> RuntimeConfig:
        for k, v in patch.items():
            if hasattr(self.cfg, k):
                expected_type = type(getattr(self.cfg, k))
                try:
                    if expected_type is bool:
                        val = bool(v) if isinstance(v, bool) else str(v).lower() in {"1", "true", "yes", "on"}
                    elif expected_type is int:
                        val = int(v)
                    elif expected_type is float:
                        val = float(v)
                    else:
                        val = str(v)
                    setattr(self.cfg, k, val)
                except Exception:
                    pass
        if self.tts is not None:
            self.tts.rvc_pitch = self.cfg.rvc_pitch
            self.tts.speaker = self.cfg.tts_speaker
        self.ears.update_config(
            vad_rms_threshold=self.cfg.vad_rms_threshold,
            vad_speech_prob=self.cfg.vad_speech_prob,
            end_pause_sec=self.cfg.end_pause_sec,
            min_speech_sec=self.cfg.min_speech_sec,
            barge_in_enabled=self.cfg.barge_in_enabled,
            barge_in_rms=self.cfg.barge_in_rms,
            barge_in_ms=self.cfg.barge_in_ms,
            muted=self.cfg.ears_muted,
        )
        self.cfg.save()
        return self.cfg

    def _on_barge_in(self, user_id: int, rms: float, prob: float) -> None:
        self._utterance_epoch += 1
        name = self._resolve_user_name(user_id)
        logger.info("Перебита пользователем %s (rms=%.4f, prob=%.2f)", name, rms, prob)
        self.stop_speaking(mark_interrupted=True, interrupter=name)

    def stop_speaking(self, mark_interrupted: bool = False, interrupter: str = "") -> None:
        self._utterance_epoch += 1
        src = self._active_source
        if src is not None:
            src.abort()
        vc = self._active_vc
        loop = self._discord_loop
        if vc is not None and loop is not None and loop.is_running():
            def _stop_vc() -> None:
                try:
                    if vc.is_playing():
                        vc.stop()
                except Exception:
                    pass

            loop.call_soon_threadsafe(_stop_vc)
        self._speaking_flag.clear()
        if mark_interrupted:
            self.bot_state = "Перебита"
            self.push_event("barge_in", interrupter or "Собеседник", "Перебила/перебил бота на полуслове — слушаю")
            with self._history_lock:
                if self.history and self.history[-1].role == "model":
                    prev = self.history[-1].parts[0].text if self.history[-1].parts else ""
                    self.history[-1] = types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=f"{prev} [перебита на полуслове]")],
                    )
        else:
            if self.bot_running:
                self.bot_state = "Слушаю"

    def _resolve_user_name(self, user_id: int) -> str:
        client = self._discord_client
        if client is not None:
            user = client.get_user(user_id)
            if user is not None:
                return user.display_name
        return f"User-{user_id}"

    def _ask_gemini(self, prompt_text: str) -> str | None:
        if self.ai_client is None:
            logger.warning("GEMINI_API_KEY не задан — не могу сгенерировать ответ.")
            return None

        with self._history_lock:
            self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)]))
            if len(self.history) > 28:
                self.history = self.history[-28:]
            while self.history and self.history[0].role != "user":
                self.history = self.history[1:]
            contents_snapshot = list(self.history)

        sys_prompt = self.get_active_system_prompt()
        for model_name in self.fallback_models:
            try:
                resp = self.ai_client.models.generate_content(
                    model=model_name,
                    contents=contents_snapshot,
                    config=types.GenerateContentConfig(
                        system_instruction=sys_prompt,
                        temperature=0.88,
                        max_output_tokens=220,
                        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    ),
                )
                reply = (resp.text or "").strip()
                if reply:
                    with self._history_lock:
                        self.history.append(types.Content(role="model", parts=[types.Part.from_text(text=reply)]))
                    return reply
            except Exception as exc:
                logger.warning("Gemini (%s) ошибка: %s", model_name, exc)
        return None

    def _speak_text(self, text: str, epoch: Optional[int] = None) -> None:
        if self.cfg.speak_muted or self.tts is None:
            return
        clean_text = re.sub(r"\[\[.*?\]\]", "", text).strip()
        if not clean_text:
            return
        if epoch is not None and epoch != self._utterance_epoch:
            return

        self.bot_state = "Генерирую голос"
        wav = self.tts.synthesize(clean_text)
        t = self.tts.last_timings
        self._last_latencies["silero"] = round(t.get("silero", 0.0), 3)
        self._last_latencies["rvc"] = round(t.get("rvc", 0.0), 3)
        self._last_latencies["tts_total"] = round(t.get("total", 0.0), 3)

        if len(wav) == 0:
            self.bot_state = "Слушаю"
            return
        if epoch is not None and epoch != self._utterance_epoch:
            logger.info("Реплика отменена (успели перебить во время генерации).")
            self.bot_state = "Слушаю"
            return

        vc = self._active_vc
        loop = self._discord_loop
        if vc is None or not vc.is_connected() or loop is None or not loop.is_running():
            logger.warning("Не подключена к голосовому каналу — не могу озвучить: %s", clean_text)
            self.bot_state = "Ожидание канала"
            return

        src = NumpyPCMAudioSource(wav)
        done_evt = threading.Event()
        self._active_source = src
        self._speaking_flag.set()
        self.bot_state = "Говорю"
        self._last_activity_ts = time.monotonic()
        self.push_event("voice_out", "Бот", clean_text, dict(self._last_latencies))

        def _after_play(err: Optional[Exception]) -> None:
            if err:
                logger.warning("Ошибка воспроизведения в VC: %s", err)
            self._speaking_flag.clear()
            done_evt.set()

        def _start_play() -> None:
            try:
                if vc.is_playing():
                    vc.stop()
                vc.play(src, after=_after_play)
            except Exception as exc:
                logger.warning("Не удалось запустить vc.play: %s", exc)
                self._speaking_flag.clear()
                done_evt.set()

        loop.call_soon_threadsafe(_start_play)
        done_evt.wait(timeout=max(5.0, len(wav) / 48000.0 + 3.0))
        if self._active_source is src:
            self._active_source = None
        self._speaking_flag.clear()
        self._last_activity_ts = time.monotonic()
        if self.bot_running:
            self.bot_state = "Слушаю"

    def say_manual(self, text: str) -> None:
        self._utterance_epoch += 1
        ep = self._utterance_epoch
        threading.Thread(target=self._speak_text, args=(text, ep), daemon=True).start()

    def _schedule_dm_invite(self, user_id: int, display_name: str, reason: str, force: bool = False) -> None:
        if not self.cfg.auto_dm_invite and not force:
            return
        now = time.time()
        last = self.dm_timestamps.get(user_id, 0.0)
        cooldown_sec = max(60, self.cfg.dm_cooldown_hours * 3600)
        if not force and (now - last) < cooldown_sec:
            logger.info("Инвайт для %s пропущен (уже отправляли недавно).", display_name)
            return

        loop = self._discord_loop
        client = self._discord_client
        if loop is None or client is None or not loop.is_running():
            return

        self.dm_timestamps[user_id] = now
        asyncio.run_coroutine_threadsafe(
            self._send_dm_invite_coro(user_id, display_name, reason),
            loop,
        )

    async def _send_dm_invite_coro(self, user_id: int, display_name: str, reason: str) -> None:
        client = self._discord_client
        invite = self.cfg.invite_link.strip()
        if client is None or not invite:
            if not invite:
                logger.warning("ЛС-инвайт пропущен: сначала настройте invite_link.")
                self.push_event("system", "ЛС", "Инвайт не отправлен: ссылка не настроена.")
            return
        try:
            user = client.get_user(user_id) or await client.fetch_user(user_id)
            if user is None or user.bot or user.id == (client.user.id if client.user else 0):
                return
            dm = user.dm_channel or await user.create_dm()
            async with dm.typing():
                await asyncio.sleep(random.uniform(1.6, 3.4))
            variants = [
                f"Привет! Вот ссылка, которую ты просил: {invite}",
                f"Держи запрошенную ссылку: {invite}",
                f"Вот ссылка: {invite}",
            ]
            msg_text = random.choice(variants)
            await dm.send(msg_text)
            self.dm_sent_ledger[str(user_id)] = {
                "user_id": str(user_id),
                "username": display_name,
                "ts": time.strftime("%H:%M:%S"),
                "reason": reason[:60],
            }
            logger.info("Отправила инвайт в ЛС пользователю %s (%d)", display_name, user_id)
            self.push_event("dm_sent", display_name, msg_text)
        except Exception as exc:
            logger.warning("Не удалось отправить ЛС %s (%d): %s", display_name, user_id, exc)
            self.push_event("system", "ЛС Ошибка", f"Не смогла написать {display_name}: {exc}")

    def _speech_consumer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item: UtteranceItem = self.ears.utterance_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if self.stt is None or not self.bot_running:
                continue

            epoch_at_start = self._utterance_epoch
            t0 = time.perf_counter()
            segments, _ = self.stt.transcribe(
                item.audio_16k,
                language="ru",
                beam_size=1,
                vad_filter=False,  # StreamingEars already performed Silero VAD segmentation
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            t_stt = time.perf_counter() - t0
            self._last_latencies["stt"] = round(t_stt, 3)

            if not text or len(text) < 2:
                continue
            low = text.lower()
            if any(h in low for h in HALLUCINATIONS):
                continue

            name = self._resolve_user_name(item.user_id)
            self._last_activity_ts = time.monotonic()
            logger.info("Услышала голос [%s] (%.2fs): %s", name, t_stt, text)
            self.push_event("voice_in", name, text, {"user_id": str(item.user_id), "stt": round(t_stt, 3)})

            self.bot_state = "Думаю"
            t0 = time.perf_counter()
            raw_reply = self._ask_gemini(f"[Голос | {name}]: {text}")
            self._last_latencies["llm"] = round(time.perf_counter() - t0, 3)
            if not raw_reply:
                self.bot_state = "Слушаю"
                continue

            wants_dm = "[[DM_INVITE]]" in raw_reply or bool(JOIN_INTENT_RE.search(text))
            if wants_dm and item.user_id:
                self._schedule_dm_invite(item.user_id, name, text)

            self._speak_text(raw_reply, epoch=epoch_at_start)

    def _promo_loop(self) -> None:
        while not self._stop_event.wait(5.0):
            if not self.bot_running or not self.vc_connected or not self.cfg.promo_enabled:
                continue
            if self.cfg.speak_muted or self.is_speaking():
                continue
            # Need at least 1 other member in VC
            others = [m for m in self.vc_members if str(m["user_id"]) != str(self.discord_user_id)]
            if not others:
                continue
            now = time.monotonic()
            if (now - self._last_activity_ts) < max(30, self.cfg.promo_interval_sec):
                continue
            if (now - self._last_promo_ts) < max(30, self.cfg.promo_interval_sec):
                continue
            self.trigger_promo_now()

    def trigger_promo_now(self) -> None:
        if not self.models_ready:
            return
        self._last_promo_ts = time.monotonic()
        self._utterance_epoch += 1
        ep = self._utterance_epoch
        threading.Thread(target=self._promo_worker, args=(ep,), daemon=True).start()

    def _promo_worker(self, epoch: int) -> None:
        self.bot_state = "Думаю"
        prompt = (
            "[Системная подсказка: в голосовом канале тишина. Скажи короткую нейтральную реплику, "
            "уместную в разговоре; не рекламируй продукты, серверы или услуги.]"
        )
        reply = self._ask_gemini(prompt)
        if reply:
            self.push_event("promo", "Промо", re.sub(r"\[\[.*?\]\]", "", reply).strip())
            self._speak_text(reply, epoch=epoch)
        else:
            self.bot_state = "Слушаю"

    def send_vc_chat_text(self, text: str) -> None:
        client = self._discord_client
        loop = self._discord_loop
        if client is None or loop is None or not loop.is_running() or not text.strip():
            return
        configured_id = self.cfg.target_channel_id.strip()
        target_id = int(configured_id) if configured_id.isdecimal() else None
        ch_id = self.current_channel_id or target_id
        if ch_id is None:
            logger.warning("Не отправляю сообщение: голосовой канал ещё не выбран.")
            return

        async def _send() -> None:
            ch = client.get_channel(ch_id) or await client.fetch_channel(ch_id)
            if ch is not None and hasattr(ch, "send"):
                await ch.send(text.strip())
                self.push_event("system", "Чат (отправлено)", text.strip())

        asyncio.run_coroutine_threadsafe(_send(), loop)

    # --- Discord Client Lifecycle ---
    def start_discord(self) -> None:
        if self.bot_running:
            return
        if not self.user_token:
            self.push_event("system", "Ошибка", "Не задан USER_TOKEN в .env!")
            logger.error("Не задан USER_TOKEN в .env!")
            return
        self._manual_leave = False
        self.bot_running = True
        self.bot_state = "Подключаюсь к Discord"
        self.ears.start()
        self._discord_thread = threading.Thread(target=self._run_discord_thread, daemon=True, name="discord-selfbot")
        self._discord_thread.start()

    def stop_discord(self) -> None:
        self._manual_leave = True
        self.bot_running = False
        self.bot_state = "Остановлен"
        self.stop_speaking()
        if self._active_receiver is not None:
            self._active_receiver.stop()
            self._active_receiver = None
        self.ears.stop()

        loop = self._discord_loop
        client = self._discord_client
        if loop is not None and client is not None and loop.is_running():
            async def _close() -> None:
                try:
                    if self._active_vc is not None and self._active_vc.is_connected():
                        await self._active_vc.disconnect(force=True)
                except Exception:
                    pass
                try:
                    await client.close()
                except Exception:
                    pass

            asyncio.run_coroutine_threadsafe(_close(), loop)
        self.vc_connected = False
        self.current_channel_id = None
        self.vc_members = []

    def reconnect_vc(self) -> None:
        self._manual_leave = False
        loop = self._discord_loop
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(self._connect_target_vc(), loop)

    def disconnect_vc(self) -> None:
        self._manual_leave = True
        loop = self._discord_loop
        if loop is not None and loop.is_running():
            async def _dc() -> None:
                if self._active_receiver is not None:
                    self._active_receiver.stop()
                    self._active_receiver = None
                if self._active_vc is not None:
                    try:
                        await self._active_vc.disconnect(force=True)
                    except Exception:
                        pass
                    self._active_vc = None
                self.vc_connected = False
                self.current_channel_id = None
                self.vc_members = []
                self.bot_state = "Без канала"

            asyncio.run_coroutine_threadsafe(_dc(), loop)

    def _run_discord_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._discord_loop = loop
        controller = self

        class VoiceChatSelfBot(discord.Client):
            async def on_ready(self) -> None:
                controller.discord_user_name = str(self.user)
                controller.discord_user_id = self.user.id if self.user else None
                logger.info("Селф-бот вошёл в Discord: %s (%s)", controller.discord_user_name, controller.discord_user_id)
                controller.push_event("system", "Discord", f"Авторизован как {controller.discord_user_name}")
                if controller.cfg.auto_join_vc:
                    await controller._connect_target_vc()

            async def on_voice_state_update(
                self,
                member: discord.Member,
                before: discord.VoiceState,
                after: discord.VoiceState,
            ) -> None:
                self_uid = self.user.id if self.user else 0

                # Track the bot itself (especially when Join-to-Create moves us to a newly created VC)
                if member.id == self_uid:
                    if after.channel is not None:
                        prev_id = controller.current_channel_id
                        controller.current_channel_id = after.channel.id
                        controller.channel_name = after.channel.name
                        if getattr(after.channel, "guild", None):
                            controller.guild_name = after.channel.guild.name
                        controller.vc_connected = True
                        if isinstance(after.channel, discord.VoiceChannel):
                            controller._refresh_vc_members(after.channel)
                        if prev_id != after.channel.id:
                            controller.bot_state = "Слушаю"
                            msg = (
                                f"Перекинуло в созданный ГС #{after.channel.name} ({after.channel.id})"
                                if str(after.channel.id) != controller.cfg.target_channel_id
                                else f"Зашла в ГС #{after.channel.name} ({after.channel.id})"
                            )
                            logger.info(msg)
                            controller.push_event("system", "Канал", msg)
                    elif before.channel is not None:
                        controller.vc_connected = False
                        controller.current_channel_id = None
                        controller.vc_members = []
                        controller.bot_state = "Отключена от ГС"
                        controller.push_event("system", "Канал", "Отключена от голосового канала.")
                        if controller.bot_running and not controller._manual_leave and controller.cfg.auto_join_vc:
                            asyncio.create_task(controller._auto_rejoin_after(4.0))
                    return

                configured_id = controller.cfg.target_channel_id.strip()
                target_id = int(configured_id) if configured_id.isdecimal() else None
                active_id = controller.current_channel_id or target_id
                if (before.channel and before.channel.id == active_id) or (after.channel and after.channel.id == active_id):
                    ch = after.channel if (after.channel and after.channel.id == active_id) else before.channel
                    if isinstance(ch, discord.VoiceChannel):
                        controller._refresh_vc_members(ch)

                # Greet newly joined user in current active VC (including dynamic created room)
                if (
                    controller.cfg.greet_on_join
                    and controller.vc_connected
                    and not member.bot
                    and after.channel is not None
                    and active_id is not None
                    and after.channel.id == active_id
                    and (before.channel is None or before.channel.id != active_id)
                ):
                    now = time.monotonic()
                    if (now - controller._greeted_at.get(member.id, 0.0)) > 600.0 and not controller.is_speaking():
                        controller._greeted_at[member.id] = now
                        controller._last_activity_ts = now
                        threading.Thread(
                            target=controller._handle_join_greet,
                            args=(member.display_name,),
                            daemon=True,
                        ).start()

            async def on_message(self, message: discord.Message) -> None:
                if not controller.bot_running or not controller.cfg.reply_vc_text_chat:
                    return
                if message.author.bot or (self.user and message.author.id == self.user.id):
                    return
                configured_id = controller.cfg.target_channel_id.strip()
                target_id = int(configured_id) if configured_id.isdecimal() else None
                allowed_channels = {target_id} if target_id is not None else set()
                if controller.current_channel_id is not None:
                    allowed_channels.add(controller.current_channel_id)
                if message.channel.id not in allowed_channels:
                    return
                content = (message.content or "").strip()
                if not content:
                    return

                controller._last_activity_ts = time.monotonic()
                name = message.author.display_name
                logger.info("Чат голосового канала [%s]: %s", name, content)
                controller.push_event("chat_in", name, content, {"user_id": str(message.author.id)})

                threading.Thread(
                    target=controller._handle_vc_chat_message,
                    args=(message.author.id, name, content),
                    daemon=True,
                ).start()

        client = VoiceChatSelfBot()
        self._discord_client = client
        try:
            loop.run_until_complete(client.start(self.user_token))
        except Exception as exc:
            logger.error("Discord self-bot остановлен с ошибкой: %s", exc)
            self.push_event("system", "Discord Ошибка", str(exc))
        finally:
            self.bot_running = False
            self.vc_connected = False
            self.bot_state = "Остановлен"
            try:
                loop.close()
            except Exception:
                pass

    def _refresh_vc_members(self, channel: discord.VoiceChannel) -> None:
        self.vc_members = [
            {
                "user_id": str(m.id),
                "name": m.display_name,
                "muted": bool(m.voice and (m.voice.self_mute or m.voice.mute)),
                "deaf": bool(m.voice and (m.voice.self_deaf or m.voice.deaf)),
            }
            for m in channel.members
        ]

    async def _auto_rejoin_after(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self.bot_running and not self._manual_leave and not self.vc_connected:
            logger.info("Повторный вход в канал-триггер %s...", self.cfg.target_channel_id)
            await self._connect_target_vc()

    async def _connect_target_vc(self) -> None:
        client = self._discord_client
        if client is None:
            return
        try:
            target_id = int(self.cfg.target_channel_id)
        except ValueError:
            logger.error("Некорректный ID канала: %s", self.cfg.target_channel_id)
            return

        ch = client.get_channel(target_id)
        if ch is None:
            try:
                ch = await client.fetch_channel(target_id)
            except Exception as exc:
                logger.error("Не удалось найти канал %s: %s", target_id, exc)
                self.push_event("system", "Канал", f"Не найден канал {target_id}: {exc}")
                return

        if not isinstance(ch, (discord.VoiceChannel, discord.StageChannel)):
            logger.error("Канал %s не является голосовым (%s).", target_id, type(ch).__name__)
            return

        if self._active_receiver is not None:
            self._active_receiver.stop()
            self._active_receiver = None

        if self._active_vc is not None and self._active_vc.is_connected():
            try:
                await self._active_vc.disconnect(force=True)
            except Exception:
                pass

        receiver = DiscordVoiceReceiver(
            voice_client=None,
            on_audio_16k=self.ears.feed_audio,
            on_user_disconnect=self.ears.remove_user,
        )

        self.guild_name = ch.guild.name if getattr(ch, "guild", None) else "Неизвестный сервер"
        self.channel_name = ch.name
        logger.info("Подключаюсь к голосовому каналу #%s (%s)...", ch.name, self.guild_name)
        try:
            vc = await ch.connect(
                cls=lambda cli, vc_ch: ObservableVoiceClient(cli, vc_ch, ws_hook=receiver.on_voice_ws_message),
                self_deaf=False,
                self_mute=False,
                reconnect=True,
                timeout=30.0,
            )
            receiver.attach(vc)
            receiver.start()
            self._active_vc = vc
            self._active_receiver = receiver
            self.vc_connected = True
            self.bot_state = "Слушаю"
            actual_ch = getattr(vc, "channel", None) or ch
            self.current_channel_id = actual_ch.id
            self.channel_name = actual_ch.name
            if getattr(actual_ch, "guild", None):
                self.guild_name = actual_ch.guild.name
            if isinstance(actual_ch, discord.VoiceChannel):
                self._refresh_vc_members(actual_ch)
            logger.info("Успешно зашла в войс #%s (%s, id=%s)!", actual_ch.name, self.guild_name, actual_ch.id)
            self.push_event("system", "Войс", f"Зашла в канал #{actual_ch.name} ({self.guild_name})")
        except Exception as exc:
            self.vc_connected = False
            self.current_channel_id = None
            self.bot_state = "Ошибка канала"
            logger.exception("Ошибка входа в войс %s: %s", target_id, exc)
            self.push_event("system", "Войс Ошибка", str(exc))

    def _handle_join_greet(self, display_name: str) -> None:
        if not self.models_ready:
            return
        ep = self._utterance_epoch
        raw = self._ask_gemini(
            f"[Событие: пользователь {display_name} только что зашёл в голосовой канал. Поздоровайся коротко и по-дружески.]"
        )
        if raw:
            self._speak_text(raw, epoch=ep)

    def _handle_vc_chat_message(self, user_id: int, display_name: str, content: str) -> None:
        if not self.models_ready:
            return
        ep = self._utterance_epoch
        self.bot_state = "Думаю"
        t0 = time.perf_counter()
        raw_reply = self._ask_gemini(f"[Чат голосового канала | {display_name}]: {content}")
        self._last_latencies["llm"] = round(time.perf_counter() - t0, 3)
        if not raw_reply:
            self.bot_state = "Слушаю"
            return

        wants_dm = "[[DM_INVITE]]" in raw_reply or bool(JOIN_INTENT_RE.search(content))
        if wants_dm:
            self._schedule_dm_invite(user_id, display_name, content)
        self._speak_text(raw_reply, epoch=ep)

    def clear_history(self) -> None:
        with self._history_lock:
            self.history.clear()
        self.push_event("system", "Память", "Контекст диалога очищен.")

    def get_snapshot(self) -> dict[str, Any]:
        ear_snap = self.ears.get_snapshot()
        rx = self._active_receiver
        rx_stats = (
            {
                "packets_rx": rx.packets_rx,
                "packets_decoded": rx.packets_decoded,
                "decrypt_errors": rx.decrypt_errors,
                "dave_errors": rx.dave_errors,
                "unknown_ssrc": rx.unknown_ssrc,
                "ssrc_count": len(rx.get_known_ssrc_map()),
            }
            if rx
            else {"packets_rx": 0, "packets_decoded": 0, "decrypt_errors": 0, "dave_errors": 0, "unknown_ssrc": 0, "ssrc_count": 0}
        )
        return {
            "models_ready": self.models_ready,
            "models_status": self.models_status,
            "bot_running": self.bot_running,
            "bot_state": self.bot_state,
            "is_speaking": self.is_speaking(),
            "discord_user": self.discord_user_name,
            "guild_name": self.guild_name,
            "channel_name": self.channel_name,
            "current_channel_id": str(self.current_channel_id) if self.current_channel_id else None,
            "vc_connected": self.vc_connected,
            "vc_members": self.vc_members,
            "token_present": bool(self.user_token),
            "gemini_present": bool(self.gemini_api_key),
            "latencies": self._last_latencies,
            "rx": rx_stats,
            "ears": ear_snap,
            "dm_sent": list(self.dm_sent_ledger.values())[-30:],
            "config": asdict(self.cfg),
            "presets": PERSONA_PRESETS,
            "events": list(self.events)[-60:],
            "logs": list(self.logs)[-120:],
        }
