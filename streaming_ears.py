"""Always-on per-user streaming ears with Silero VAD, pause segmentation, ring buffer, and barge-in."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
from faster_whisper import vad as fw_vad

logger = logging.getLogger("streaming-ears")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512      # 32 ms @ 16 kHz (Silero VAD step)
CONTEXT_SAMPLES = 64     # Silero VAD lookback context


@dataclass
class EarConfig:
    vad_rms_threshold: float = 0.008
    vad_speech_prob: float = 0.45
    end_pause_sec: float = 1.05
    min_speech_sec: float = 0.35
    max_utterance_sec: float = 14.0
    pre_roll_frames: int = 10          # ~320 ms
    barge_in_enabled: bool = True
    barge_in_rms: float = 0.015
    barge_in_ms: int = 160             # sustained human speech ms required to interrupt
    muted: bool = False


@dataclass
class UtteranceItem:
    user_id: int
    audio_16k: np.ndarray
    duration_sec: float
    peak_rms: float
    created_at: float = field(default_factory=time.time)


class UserEarStream:
    """Per-user streaming VAD & bounded audio buffer."""

    def __init__(self, user_id: int, vad_session) -> None:
        self.user_id = user_id
        self._session = vad_session
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

        self._pre_roll: deque[np.ndarray] = deque(maxlen=10)
        self._speech_frames: list[np.ndarray] = []
        self._speech_frame_cap = 450  # ~14.4s max in memory

        self.in_speech = False
        self.speech_start_ts = 0.0
        self.last_voice_ts = 0.0
        self.last_packet_ts = time.monotonic()
        self.last_rms = 0.0
        self.peak_rms = 0.0
        self.last_prob = 0.0
        self._utterance_peak_rms = 0.0
        self._speech_only_frames = 0
        self._silence_frames = 0
        self._barge_hits = 0
        self._barge_triggered = False

    def reset_vad_state(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)
        self._barge_hits = 0
        self._barge_triggered = False

    def reset_capture(self) -> None:
        self._speech_frames.clear()
        self._pre_roll.clear()
        self.in_speech = False
        self._utterance_peak_rms = 0.0
        self._speech_only_frames = 0
        self._silence_frames = 0
        self._barge_hits = 0
        self._barge_triggered = False

    def feed(
        self,
        samples_16k: np.ndarray,
        cfg: EarConfig,
        bot_speaking: bool,
        on_utterance: Callable[[UtteranceItem], None],
        on_barge_in: Optional[Callable[[int, float, float], None]],
    ) -> None:
        now = time.monotonic()
        self.last_packet_ts = now

        if len(samples_16k) == 0:
            return

        # Hard cap pending buffer so it can never grow unbounded
        if len(self._pending) > SAMPLE_RATE:
            self._pending = self._pending[-FRAME_SAMPLES:]
        self._pending = np.concatenate((self._pending, samples_16k.astype(np.float32, copy=False)))

        required_barge_frames = max(1, int(round((cfg.barge_in_ms / 1000.0) / (FRAME_SAMPLES / SAMPLE_RATE))))

        if self._pre_roll.maxlen != cfg.pre_roll_frames:
            self._pre_roll = deque(self._pre_roll, maxlen=max(2, cfg.pre_roll_frames))

        while len(self._pending) >= FRAME_SAMPLES:
            frame = self._pending[:FRAME_SAMPLES]
            self._pending = self._pending[FRAME_SAMPLES:]

            rms = float(np.sqrt(np.mean(frame * frame)))
            self.last_rms = rms
            if rms > self.peak_rms:
                self.peak_rms = rms

            vad_in = np.concatenate((self._context, frame))[None, :]
            self._context = frame[-CONTEXT_SAMPLES:].copy()
            out, self._h, self._c = self._session.run(
                None,
                {"input": vad_in, "h": self._h, "c": self._c},
            )
            prob = float(np.asarray(out).reshape(-1)[0])
            self.last_prob = prob

            if cfg.muted:
                self.reset_capture()
                continue

            is_voice = (rms >= cfg.vad_rms_threshold) and (prob >= cfg.vad_speech_prob)
            frame_dur = FRAME_SAMPLES / float(SAMPLE_RATE)

            # Barge-in check while bot is speaking
            if bot_speaking and cfg.barge_in_enabled:
                if (rms >= cfg.barge_in_rms) and (prob >= cfg.vad_speech_prob):
                    self._barge_hits += 1
                    if not self._barge_triggered and self._barge_hits >= required_barge_frames:
                        self._barge_triggered = True
                        if on_barge_in is not None:
                            on_barge_in(self.user_id, rms, prob)
                else:
                    self._barge_hits = max(0, self._barge_hits - 1)
            else:
                self._barge_hits = 0
                self._barge_triggered = False

            if is_voice:
                if not self.in_speech:
                    self.in_speech = True
                    self.speech_start_ts = now
                    self._speech_frames = list(self._pre_roll)
                    self._utterance_peak_rms = rms
                    self._speech_only_frames = 1
                else:
                    self._speech_only_frames += 1
                    if rms > self._utterance_peak_rms:
                        self._utterance_peak_rms = rms
                self._silence_frames = 0
                self.last_voice_ts = now
                self._speech_frames.append(frame)

                if len(self._speech_frames) >= self._speech_frame_cap or (len(self._speech_frames) * frame_dur) >= cfg.max_utterance_sec:
                    self._flush_utterance(cfg, on_utterance, force=True)
            elif self.in_speech:
                self._speech_frames.append(frame)
                self._silence_frames += 1
                if (self._silence_frames * frame_dur) >= cfg.end_pause_sec or (now - self.last_voice_ts) >= cfg.end_pause_sec:
                    self._flush_utterance(cfg, on_utterance, force=False)
            else:
                self._pre_roll.append(frame)

    def tick(self, cfg: EarConfig, on_utterance: Callable[[UtteranceItem], None]) -> None:
        """Flushes completed speech even if Discord stopped sending RTP packets (e.g., PTT release)."""
        if not self.in_speech:
            return
        now = time.monotonic()
        if (now - self.last_voice_ts) >= cfg.end_pause_sec:
            self._flush_utterance(cfg, on_utterance, force=False)

    def _flush_utterance(
        self,
        cfg: EarConfig,
        on_utterance: Callable[[UtteranceItem], None],
        force: bool,
    ) -> None:
        if not self._speech_frames:
            self.in_speech = False
            return
        frame_dur = FRAME_SAMPLES / float(SAMPLE_RATE)
        speech_dur = max(self._speech_only_frames * frame_dur, self.last_voice_ts - self.speech_start_ts)
        frames = self._speech_frames
        peak = self._utterance_peak_rms
        self._speech_frames = []
        self._pre_roll.clear()
        self.in_speech = False
        self._utterance_peak_rms = 0.0
        self._speech_only_frames = 0
        self._silence_frames = 0

        if force or speech_dur >= cfg.min_speech_sec:
            audio = np.concatenate(frames).astype(np.float32, copy=False)
            on_utterance(
                UtteranceItem(
                    user_id=self.user_id,
                    audio_16k=audio,
                    duration_sec=len(audio) / float(SAMPLE_RATE),
                    peak_rms=peak,
                )
            )


class StreamingEars:
    """Thread-safe manager for per-user Silero VAD ears with bounded queue and watchdog tick."""

    def __init__(
        self,
        is_bot_speaking: Callable[[], bool],
        on_barge_in: Optional[Callable[[int, float, float], None]] = None,
        config: Optional[EarConfig] = None,
    ) -> None:
        self._vad_model = fw_vad.get_vad_model()
        self._vad_session = self._vad_model.session
        self.config = config or EarConfig()
        self._is_bot_speaking = is_bot_speaking
        self._on_barge_in = on_barge_in

        self._lock = threading.Lock()
        self._streams: dict[int, UserEarStream] = {}
        self.utterance_queue: queue.Queue[UtteranceItem] = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._tick_thread: Optional[threading.Thread] = None

        self.global_rms = 0.0
        self.global_prob = 0.0
        self.active_speaker_id: Optional[int] = None

    def start(self) -> None:
        if self._tick_thread and self._tick_thread.is_alive():
            return
        self._stop_event.clear()
        self._tick_thread = threading.Thread(target=self._tick_loop, daemon=True, name="ears-watchdog")
        self._tick_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._streams.clear()
        while not self.utterance_queue.empty():
            try:
                self.utterance_queue.get_nowait()
            except queue.Empty:
                break

    def update_config(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self.config, k):
                    setattr(self.config, k, v)

    def remove_user(self, user_id: int) -> None:
        with self._lock:
            self._streams.pop(user_id, None)

    def feed_audio(self, user_id: int, samples_16k: np.ndarray) -> None:
        bot_speaking = self._is_bot_speaking()
        with self._lock:
            stream = self._streams.get(user_id)
            if stream is None:
                stream = UserEarStream(user_id, self._vad_session)
                self._streams[user_id] = stream
            cfg = self.config
            stream.feed(
                samples_16k=samples_16k,
                cfg=cfg,
                bot_speaking=bot_speaking,
                on_utterance=self._enqueue_utterance,
                on_barge_in=self._on_barge_in,
            )
            self.global_rms = stream.last_rms
            self.global_prob = stream.last_prob
            if stream.in_speech:
                self.active_speaker_id = user_id

    def _enqueue_utterance(self, item: UtteranceItem) -> None:
        # Bounded queue: drop oldest item if Whisper falls behind so audio never clogs
        if self.utterance_queue.full():
            try:
                self.utterance_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.utterance_queue.put_nowait(item)
        except queue.Full:
            pass

    def _tick_loop(self) -> None:
        while not self._stop_event.wait(0.06):
            now = time.monotonic()
            max_rms = 0.0
            max_prob = 0.0
            active_uid: Optional[int] = None
            with self._lock:
                cfg = self.config
                stale_uids: list[int] = []
                for uid, stream in self._streams.items():
                    stream.tick(cfg, self._enqueue_utterance)
                    if (now - stream.last_packet_ts) > 1.5 and not stream.in_speech:
                        stream.last_rms *= 0.6
                        stream.last_prob *= 0.6
                    if stream.last_rms >= max_rms:
                        max_rms = stream.last_rms
                        max_prob = stream.last_prob
                    if stream.in_speech:
                        active_uid = uid
                    if (now - stream.last_packet_ts) > 120.0:
                        stale_uids.append(uid)
                for uid in stale_uids:
                    self._streams.pop(uid, None)
                self.global_rms = max_rms
                self.global_prob = max_prob
                self.active_speaker_id = active_uid

    def get_snapshot(self) -> dict:
        with self._lock:
            users = {}
            for uid, s in self._streams.items():
                users[str(uid)] = {
                    "user_id": str(uid),
                    "rms": round(s.last_rms, 4),
                    "peak_rms": round(s.peak_rms, 4),
                    "speech_prob": round(s.last_prob, 3),
                    "in_speech": s.in_speech,
                    "buffer_sec": round(len(s._speech_frames) * (FRAME_SAMPLES / float(SAMPLE_RATE)), 2),
                }
                s.peak_rms = s.last_rms
            return {
                "global_rms": round(self.global_rms, 4),
                "global_prob": round(self.global_prob, 3),
                "active_speaker_id": str(self.active_speaker_id) if self.active_speaker_id else None,
                "queue_size": self.utterance_queue.qsize(),
                "users": users,
            }
