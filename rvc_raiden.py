import logging
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import onnxruntime as ort
import torch
from scipy import signal

from rvc_models import SynthesizerTrnMs768NSFsid

logger = logging.getLogger("rvc-raiden")


class _NetGInferWrapper(torch.nn.Module):
    """Обёртка для экспорта SynthesizerTrnMs768NSFsid.infer в ONNX."""

    def __init__(self, net_g: SynthesizerTrnMs768NSFsid) -> None:
        super().__init__()
        self.net_g = net_g

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        return self.net_g.infer(phone, phone_lengths, pitch, nsff0, sid)


def _create_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """HTK-normalized mel filterbank matching RMVPE (librosa htk=True, norm='slaney')."""
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    min_mel = 2595.0 * np.log10(1.0 + fmin / 700.0)
    max_mel = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lower = (fftfreqs - mel_f[i]) / (mel_f[i + 1] - mel_f[i])
        upper = (mel_f[i + 2] - fftfreqs) / (mel_f[i + 2] - mel_f[i + 1])
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


class RaidenRVCConverter:
    """Локальный RVC v2 конвертер под голос Райден Сёгун (DirectML + PyTorch)."""

    def __init__(
        self,
        pth_path: str | Path,
        vec_onnx_path: str | Path,
        rmvpe_onnx_path: str | Path,
        use_dml: bool = True,
        index_path: Optional[str | Path] = None,
        index_rate: float = 0.65,
    ) -> None:
        self.pth_path = Path(pth_path)
        self.vec_onnx_path = Path(vec_onnx_path)
        self.rmvpe_onnx_path = Path(rmvpe_onnx_path)
        self.index_rate = float(index_rate)
        self.index = None
        self.big_npy = None

        if index_path and self.index_rate > 0 and Path(index_path).exists():
            try:
                idx = faiss.read_index(str(index_path))
                if idx.ntotal > 0:
                    self.index = idx
                    self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
                    logger.info("Загружен RVC индекс %s (%d векторов, rate=%.2f)", Path(index_path).name, self.index.ntotal, self.index_rate)
                else:
                    logger.info("RVC индекс %s пустой (0 векторов), работаем без индекса.", Path(index_path).name)
            except Exception as exc:
                logger.warning("Не удалось загрузить RVC индекс (%s), работаем без него.", exc)
                self.index = None
                self.big_npy = None

        providers = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if use_dml and "DmlExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        logger.info("Загружаем RVC ONNX (провайдеры: %s)...", providers)
        self.vec_sess = ort.InferenceSession(str(self.vec_onnx_path), opts, providers=providers)
        self.rmvpe_sess = ort.InferenceSession(str(self.rmvpe_onnx_path), opts, providers=providers)

        cpt = torch.load(str(self.pth_path), map_location="cpu", weights_only=False)
        self.tgt_sr = int(cpt["config"][-1])
        self.net_g = SynthesizerTrnMs768NSFsid(*cpt["config"])
        self.net_g.load_state_dict(cpt["weight"], strict=True)
        self.net_g.eval()
        self.net_g.remove_weight_norm()

        self.net_g_sess: Optional[ort.InferenceSession] = None
        if use_dml and "DmlExecutionProvider" in providers:
            self.net_g_sess = self._load_or_export_net_g_onnx(opts, providers)

        self.last_timings: dict[str, float] = {}
        self.mel_basis = torch.from_numpy(_create_mel_filterbank()).float()
        self.hann_win = torch.hann_window(1024).float()
        self.cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
        self.cents_mapping = np.pad(self.cents_mapping, (4, 4))
        logger.info(
            "Голос RVC (%s, %d Hz, net_g=%s) готов!",
            self.pth_path.name,
            self.tgt_sr,
            "DirectML ONNX" if self.net_g_sess else "PyTorch CPU",
        )

    def _load_or_export_net_g_onnx(
        self,
        opts: ort.SessionOptions,
        providers: list[str],
    ) -> Optional[ort.InferenceSession]:
        onnx_path = self.pth_path.with_suffix(".onnx")
        if not onnx_path.exists():
            tmp_path = self.pth_path.with_suffix(".tmp.onnx")
            logger.info("Экспортируем %s в ONNX для ускорения на GPU (DirectML)...", self.pth_path.name)
            try:
                wrapper = _NetGInferWrapper(self.net_g).eval()
                dummy_phone = torch.randn(1, 200, 768)
                dummy_len = torch.LongTensor([200])
                dummy_pitch = torch.randint(1, 255, (1, 200))
                dummy_nsff0 = torch.abs(torch.randn(1, 200)) * 200.0 + 50.0
                dummy_sid = torch.LongTensor([0])
                with torch.no_grad():
                    torch.onnx.export(
                        wrapper,
                        (dummy_phone, dummy_len, dummy_pitch, dummy_nsff0, dummy_sid),
                        str(tmp_path),
                        opset_version=17,
                        dynamo=False,
                        input_names=["phone", "phone_lengths", "pitch", "nsff0", "sid"],
                        output_names=["audio"],
                        dynamic_axes={
                            "phone": {1: "t"},
                            "pitch": {1: "t"},
                            "nsff0": {1: "t"},
                            "audio": {2: "samples"},
                        },
                    )
                tmp_path.replace(onnx_path)
            except Exception as exc:
                logger.warning("Не удалось экспортировать ONNX (%s), остаёмся на PyTorch CPU.", exc)
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                return None

        try:
            return ort.InferenceSession(str(onnx_path), opts, providers=providers)
        except Exception as exc:
            logger.warning("Не удалось загрузить %s (%s), остаёмся на PyTorch CPU.", onnx_path.name, exc)
            return None

    def _extract_vec(self, audio_16k: np.ndarray) -> np.ndarray:
        inp = audio_16k[np.newaxis, np.newaxis, :].astype(np.float32)
        try:
            feats = self.vec_sess.run(None, {"source": inp})[0]
        except Exception as exc:
            logger.warning("DirectML fallback на CPU для ContentVec (%s)", exc)
            self.vec_sess = ort.InferenceSession(
                str(self.vec_onnx_path), providers=["CPUExecutionProvider"]
            )
            feats = self.vec_sess.run(None, {"source": inp})[0]

        if self.index is not None and self.big_npy is not None and self.index_rate > 0:
            npy = np.ascontiguousarray(feats[0], dtype=np.float32)
            score, ix = self.index.search(npy, k=8)
            valid = ix >= 0
            if np.any(valid):
                safe_ix = np.where(valid, ix, 0)
                weight = np.where(valid, np.square(1.0 / np.maximum(score, 1e-6)), 0.0)
                w_sum = np.sum(weight, axis=1, keepdims=True)
                has_hit = w_sum > 0
                safe_sum = np.where(has_hit, w_sum, 1.0)
                weight = weight / safe_sum
                retrieved = np.sum(self.big_npy[safe_ix] * np.expand_dims(weight, axis=2), axis=1)
                feats[0] = np.where(has_hit, self.index_rate * retrieved + (1.0 - self.index_rate) * npy, npy)

        return np.repeat(feats, 2, axis=1).astype(np.float32)

    def _extract_f0_rmvpe(self, audio_16k: np.ndarray, thred: float = 0.03) -> np.ndarray:
        wav_t = torch.from_numpy(audio_16k).float().unsqueeze(0)
        stft = torch.stft(
            wav_t,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            window=self.hann_win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = torch.abs(stft)
        mel = torch.matmul(self.mel_basis, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5)).numpy()  # [1, 128, T]

        n_frames = log_mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            log_mel = np.pad(log_mel, ((0, 0), (0, 0), (0, n_pad)), mode="edge")

        try:
            salience = self.rmvpe_sess.run(None, {"input": log_mel.astype(np.float32)})[0]
        except Exception as exc:
            logger.warning("DirectML fallback на CPU для RMVPE (%s)", exc)
            self.rmvpe_sess = ort.InferenceSession(
                str(self.rmvpe_onnx_path), providers=["CPUExecutionProvider"]
            )
            salience = self.rmvpe_sess.run(None, {"input": log_mel.astype(np.float32)})[0]

        salience = salience[0, :n_frames, :]  # [T, 360]
        center = np.argmax(salience, axis=1)
        sal_pad = np.pad(salience, ((0, 0), (4, 4)))
        center_pad = center + 4

        todo_cents = np.zeros(n_frames, dtype=np.float32)
        for idx in range(n_frames):
            c = center_pad[idx]
            if salience[idx, center[idx]] > thred:
                sl = sal_pad[idx, c - 4 : c + 5]
                ct = self.cents_mapping[c - 4 : c + 5]
                denom = np.sum(sl)
                if denom > 1e-8:
                    todo_cents[idx] = np.sum(sl * ct) / denom

        f0 = 10.0 * (2.0 ** (todo_cents / 1200.0))
        f0[todo_cents == 0.0] = 0.0
        return f0.astype(np.float32)

    @staticmethod
    def _quantize_pitch(f0: np.ndarray) -> np.ndarray:
        f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        mask = f0_mel > 0
        f0_mel[mask] = (f0_mel[mask] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_mel[f0_mel <= 1.0] = 1.0
        f0_mel[f0_mel > 255.0] = 255.0
        coarse = np.rint(f0_mel).astype(np.int64)
        coarse[f0 <= 0] = 1
        return coarse

    def convert(
        self,
        audio: np.ndarray,
        input_sr: int = 48000,
        f0_up_key: float = 0.0,
        output_sr: int = 48000,
    ) -> np.ndarray:
        """Конвертирует аудио в голос RVC."""
        if len(audio) == 0:
            return audio

        t_start = time.perf_counter()

        # 16kHz для ContentVec + RMVPE, с небольшим отступом 0.1с по краям чтобы не резать слоги
        if input_sr != 16000:
            audio_16k = signal.resample_poly(audio.astype(np.float32), 16000, input_sr).astype(np.float32)
        else:
            audio_16k = audio.astype(np.float32)

        pad_16k = int(0.1 * 16000)
        audio_16k = np.pad(audio_16k, (pad_16k, pad_16k))

        t0 = time.perf_counter()
        feats = self._extract_vec(audio_16k)
        t_vec = time.perf_counter() - t0

        t0 = time.perf_counter()
        f0 = self._extract_f0_rmvpe(audio_16k)
        if f0_up_key != 0.0:
            f0 = f0 * (2.0 ** (f0_up_key / 12.0))
        t_rmvpe = time.perf_counter() - t0

        p_len = min(feats.shape[1], len(f0))
        if p_len < 4:
            return np.zeros(0, dtype=np.float32)

        feats = feats[:, :p_len, :]
        f0 = f0[:p_len]
        pitch_coarse = self._quantize_pitch(f0)

        t0 = time.perf_counter()
        if self.net_g_sess is not None and p_len >= 16:
            out_arr = self.net_g_sess.run(
                None,
                {
                    "phone": feats.astype(np.float32),
                    "phone_lengths": np.array([p_len], dtype=np.int64),
                    "pitch": pitch_coarse[None, :].astype(np.int64),
                    "nsff0": f0[None, :].astype(np.float32),
                    "sid": np.array([0], dtype=np.int64),
                },
            )[0]
            out_wav = out_arr[0, 0].astype(np.float32)
        else:
            with torch.no_grad():
                phone = torch.from_numpy(feats).float()
                phone_lengths = torch.LongTensor([p_len])
                pitch_t = torch.from_numpy(pitch_coarse).unsqueeze(0).long()
                nsff0 = torch.from_numpy(f0).unsqueeze(0).float()
                sid = torch.LongTensor([0])
                out = self.net_g.infer(phone, phone_lengths, pitch_t, nsff0, sid)
                out_wav = out[0, 0].cpu().numpy().astype(np.float32)
        t_net_g = time.perf_counter() - t0

        pad_tgt = int(0.1 * self.tgt_sr)
        if len(out_wav) > 2 * pad_tgt:
            out_wav = out_wav[pad_tgt:-pad_tgt]

        if self.tgt_sr != output_sr:
            out_wav = signal.resample_poly(out_wav, output_sr, self.tgt_sr).astype(np.float32)

        peak = float(np.max(np.abs(out_wav)))
        if peak > 0.01:
            out_wav = out_wav * (0.88 / peak)

        self.last_timings = {
            "vec": t_vec,
            "rmvpe": t_rmvpe,
            "net_g": t_net_g,
            "total": time.perf_counter() - t_start,
        }
        return out_wav
