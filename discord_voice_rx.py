"""Discord Voice RTP + DAVE E2EE + Opus receiver and PCM AudioSource for discord.py-self."""

from __future__ import annotations

import logging
import struct
import threading
import time
from typing import Any, Callable, Optional

import davey
import discord
import nacl.secret
import numpy as np
from scipy import signal

logger = logging.getLogger("discord-voice-rx")

AudioCallback = Callable[[int, np.ndarray], None]

OPUS_SILENCE = b"\xf8\xff\xfe"


def ensure_opus_loaded() -> bool:
    """Loads bundled libopus DLL from discord.py-self if not already loaded."""
    if discord.opus.is_loaded():
        return True
    try:
        discord.opus._load_default()
        return discord.opus.is_loaded()
    except Exception as exc:
        logger.error("Не удалось загрузить libopus: %s", exc)
        return False


def _strip_pad_in_place(payload: bytes, has_pad: bool) -> bytes:
    if not has_pad or not payload:
        return payload
    pad_len = payload[-1]
    if 0 < pad_len <= len(payload):
        return payload[:-pad_len]
    return payload


class NumpyPCMAudioSource(discord.AudioSource):
    """Stream 48 kHz mono float32 numpy audio as 48 kHz stereo 16-bit PCM frames."""

    FRAME_BYTES = 3840  # 20 ms @ 48kHz, 2 channels, int16 (960 * 2 * 2)

    def __init__(self, audio_48k_mono: np.ndarray, gain: float = 1.0) -> None:
        clipped = np.clip(audio_48k_mono.astype(np.float32) * gain, -1.0, 1.0)
        pcm_i16 = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm_i16, pcm_i16)).reshape(-1)
        self._buf = stereo.tobytes()
        self._offset = 0
        self._aborted = threading.Event()

    def is_opus(self) -> bool:
        return False

    def abort(self) -> None:
        self._aborted.set()

    def read(self) -> bytes:
        if self._aborted.is_set() or self._offset >= len(self._buf):
            return b""
        end = self._offset + self.FRAME_BYTES
        chunk = self._buf[self._offset : end]
        self._offset = end
        if len(chunk) < self.FRAME_BYTES:
            chunk = chunk + b"\x00" * (self.FRAME_BYTES - len(chunk))
        return chunk

    def cleanup(self) -> None:
        self._aborted.set()


class DiscordVoiceReceiver:
    """Hooks VoiceConnectionState SocketReader + Voice WS to emit per-user 16 kHz float32 audio."""

    def __init__(
        self,
        voice_client: Optional[discord.VoiceClient],
        on_audio_16k: AudioCallback,
        on_user_disconnect: Optional[Callable[[int], None]] = None,
    ) -> None:
        ensure_opus_loaded()
        self.vc = voice_client
        self.on_audio_16k = on_audio_16k
        self.on_user_disconnect = on_user_disconnect

        self._lock = threading.Lock()
        self.ssrc_to_user: dict[int, int] = {}
        self.decoders: dict[int, discord.opus.Decoder] = {}
        self._last_seq: dict[int, int] = {}
        self._active = False

        # Diagnostics
        self.packets_rx = 0
        self.packets_decoded = 0
        self.decrypt_errors = 0
        self.dave_errors = 0
        self.unknown_ssrc = 0
        self.last_rx_ts = 0.0

    def attach(self, voice_client: discord.VoiceClient) -> None:
        self.vc = voice_client

    def start(self) -> None:
        if self._active:
            return
        if self.vc is None:
            raise RuntimeError("VoiceClient не привязан (attach).")
        state = getattr(self.vc, "_connection", None)
        if state is None:
            raise RuntimeError("VoiceClient не содержит _connection.")
        reader = getattr(state, "_socket_reader", None)
        if reader is None:
            raise RuntimeError("VoiceConnectionState не содержит _socket_reader.")
        reader.register(self._on_udp_packet)
        self._active = True
        logger.info("DiscordVoiceReceiver подключён к сокету (DAVE v%s, mode=%s).", state.dave_protocol_version, state.mode)

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        try:
            state = getattr(self.vc, "_connection", None)
            if state is not None and getattr(state, "_socket_reader", None) is not None:
                state._socket_reader.unregister(self._on_udp_packet)
        except Exception:
            pass
        with self._lock:
            self.decoders.clear()
            self._last_seq.clear()

    async def on_voice_ws_message(self, ws: Any, msg: dict[str, Any]) -> None:
        """Websocket hook passed to VoiceChannel.connect() via VoiceConnectionState hook."""
        op = msg.get("op")
        data = msg.get("d") or {}

        # OP 2: READY -> fresh voice server session (initial connect or after channel move)
        if op == 2:
            with self._lock:
                self.ssrc_to_user.clear()
                self.decoders.clear()
                self._last_seq.clear()
            return

        # OP 5: SPEAKING -> {"user_id": "...", "ssrc": 12345, "speaking": 1}
        if op == 5:
            ssrc = data.get("ssrc")
            uid = data.get("user_id")
            if ssrc is not None and uid is not None:
                uid_int = int(uid)
                ssrc_int = int(ssrc)
                with self._lock:
                    prev = self.ssrc_to_user.get(ssrc_int)
                    self.ssrc_to_user[ssrc_int] = uid_int
                if prev != uid_int:
                    logger.debug("SSRC %d -> user_id %d", ssrc_int, uid_int)
        # OP 13: CLIENT_DISCONNECT -> {"user_id": "..."}
        elif op == 13:
            uid = data.get("user_id")
            if uid is not None:
                uid_int = int(uid)
                with self._lock:
                    for s in [k for k, v in self.ssrc_to_user.items() if v == uid_int]:
                        self.ssrc_to_user.pop(s, None)
                    self.decoders.pop(uid_int, None)
                    self._last_seq.pop(uid_int, None)
                if self.on_user_disconnect:
                    self.on_user_disconnect(uid_int)

    def get_known_ssrc_map(self) -> dict[int, int]:
        with self._lock:
            return dict(self.ssrc_to_user)

    def _decrypt_rtp(self, data: bytes, mode: str, secret_key: bytes) -> Optional[tuple[int, int, bytes]]:
        if len(data) < 12:
            return None
        b0, b1, seq, _ts, ssrc = struct.unpack_from(">BBHII", data, 0)
        # Filter RTP version 2 and ignore RTCP (200..204)
        if (b0 >> 6) != 2 or 200 <= b1 <= 204:
            return None

        cc = b0 & 0x0F
        has_ext = bool(b0 & 0x10)
        has_pad = bool(b0 & 0x20)
        base_hdr_len = 12 + 4 * cc
        if len(data) < base_hdr_len:
            return None

        if mode == "aead_xchacha20_poly1305_rtpsize":
            hdr_len = base_hdr_len + (4 if has_ext else 0)
            if len(data) < hdr_len + 4:
                return None
            aad = data[:hdr_len]
            nonce = data[-4:] + b"\x00" * 20
            ciphertext = data[hdr_len:-4]
            box = nacl.secret.Aead(secret_key)
            plaintext = box.decrypt(ciphertext, aad, nonce)
            if has_ext:
                ext_words = struct.unpack_from(">HH", data, base_hdr_len)[1]
                ext_bytes = 4 * ext_words
                if len(plaintext) < ext_bytes:
                    return None
                plaintext = plaintext[ext_bytes:]
            plaintext = _strip_pad_in_place(plaintext, has_pad)
            return ssrc, seq, plaintext

        box = nacl.secret.SecretBox(secret_key)
        if mode == "xsalsa20_poly1305_lite":
            if len(data) < base_hdr_len + 4:
                return None
            nonce = data[-4:] + b"\x00" * 20
            plaintext = box.decrypt(data[base_hdr_len:-4], nonce)
        elif mode == "xsalsa20_poly1305_suffix":
            if len(data) < base_hdr_len + 24:
                return None
            nonce = data[-24:]
            plaintext = box.decrypt(data[base_hdr_len:-24], nonce)
        elif mode == "xsalsa20_poly1305":
            nonce = data[:12] + b"\x00" * 12
            plaintext = box.decrypt(data[base_hdr_len:], nonce)
        else:
            return None

        if has_ext and len(plaintext) >= 4:
            ext_words = struct.unpack_from(">HH", plaintext, 0)[1]
            ext_offset = 4 + 4 * ext_words
            if len(plaintext) < ext_offset:
                return None
            plaintext = plaintext[ext_offset:]
        plaintext = _strip_pad_in_place(plaintext, has_pad)
        return ssrc, seq, plaintext

    def _on_udp_packet(self, data: bytes) -> None:
        if not self._active:
            return
        state = getattr(self.vc, "_connection", None)
        if state is None or state.secret_key is discord.utils.MISSING or not state.mode:
            return

        self.packets_rx += 1
        self.last_rx_ts = time.monotonic()

        try:
            key_bytes = bytes(state.secret_key)
            parsed = self._decrypt_rtp(data, state.mode, key_bytes)
        except Exception:
            self.decrypt_errors += 1
            return

        if parsed is None:
            return

        ssrc, seq, opus_payload = parsed
        with self._lock:
            user_id = self.ssrc_to_user.get(ssrc)
        if user_id is None:
            self.unknown_ssrc += 1
            return

        # DAVE E2EE decryption if active
        dave_session = getattr(state, "dave_session", None)
        dave_ver = getattr(state, "dave_protocol_version", 0)
        if dave_session is not None and dave_ver > 0:
            if opus_payload != OPUS_SILENCE:
                try:
                    opus_payload = dave_session.decrypt(user_id, davey.MediaType.audio, opus_payload)
                except Exception:
                    if not dave_session.can_passthrough(user_id):
                        self.dave_errors += 1
                        return

        if not opus_payload or opus_payload == OPUS_SILENCE:
            # 20 ms silence at 16 kHz -> lets streaming VAD observe natural pauses cleanly
            self.on_audio_16k(user_id, np.zeros(320, dtype=np.float32))
            return

        with self._lock:
            decoder = self.decoders.get(user_id)
            if decoder is None:
                decoder = discord.opus.Decoder()
                self.decoders[user_id] = decoder
            prev_seq = self._last_seq.get(user_id)
            self._last_seq[user_id] = seq

        try:
            # Simple PLC if a single packet dropped
            if prev_seq is not None and ((seq - prev_seq) & 0xFFFF) == 2:
                try:
                    decoder.decode(None, fec=False)
                except Exception:
                    pass
            pcm_bytes = decoder.decode(opus_payload, fec=False)
        except Exception:
            return

        if not pcm_bytes:
            return

        # Opus decodes to 48kHz stereo int16 -> mono float32 -> 16kHz (factor 3)
        pcm_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if len(pcm_i16) < 6:
            return
        mono_48k = pcm_i16.reshape(-1, 2).mean(axis=1).astype(np.float32) / 32768.0
        mono_16k = signal.resample_poly(mono_48k, 1, 3).astype(np.float32)

        self.packets_decoded += 1
        self.on_audio_16k(user_id, mono_16k)
