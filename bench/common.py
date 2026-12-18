"""Tiện ích dùng chung: đọc/ghi ảnh, degrade, metric, chạy ONNX theo tile."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODEL_CACHE = ROOT / "models_cache"
HF_BASE = "https://huggingface.co/T8RIN/imagetoolbox-models/resolve/main/"
SHAVE = 4  # cắt viền khi tính metric


# ----------------------------------------------------------------- IO
def load_models() -> list[dict]:
    return json.loads((ROOT / "bench" / "models.json").read_text(encoding="utf-8"))["models"]


def read_rgb(p) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))


def save_rgb(a: np.ndarray, p) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(p)


def hr_files(suite: str, n: int | None = None) -> list[Path]:
    files = sorted((DATA / suite / "hr").glob("*.png"))
    return files[:n] if n else files


# ------------------------------------------------------------ degrade
def _resize(a, size_wh, method):
    return np.array(Image.fromarray(a).resize(size_wh, method))


def _jpeg(a, q):
    ok, buf = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def bicubic_up(lr: np.ndarray, size_wh) -> np.ndarray:
    if (lr.shape[1], lr.shape[0]) == tuple(size_wh):
        return lr
    return _resize(lr, size_wh, Image.BICUBIC)


def degrade(hr: np.ndarray, scale: int, mode: str, seed: int, task: str | None = None) -> np.ndarray:
    """Giảm độ phân giải ảnh HR -> LR. Cùng seed => cùng LR cho mọi model.

    scale>1:
      clean : bicubic (có antialias) thuần
      real  : blur nhẹ -> resize (bicubic/bilinear/box ngẫu nhiên) -> noise -> JPEG q55-85
    scale==1 (model restore):
      unresize : thu nhỏ 2x rồi phóng bicubic lại
      deblur   : gaussian blur sigma 1.2-2.0 + JPEG q90
    """
    rng = np.random.default_rng(seed)
    h, w = hr.shape[:2]
    if scale == 1:
        if task == "unresize":
            small = _resize(hr, (w // 2, h // 2), Image.BICUBIC)
            return _resize(small, (w, h), Image.BICUBIC)
        sigma = float(rng.uniform(1.2, 2.0))
        return _jpeg(cv2.GaussianBlur(hr, (0, 0), sigma), 90)

    size = (w // scale, h // scale)
    if mode == "clean":
        return _resize(hr, size, Image.BICUBIC)

    x = cv2.GaussianBlur(hr, (0, 0), float(rng.uniform(0.4, 1.4)))
    methods = [Image.BICUBIC, Image.BILINEAR, Image.BOX]
    x = _resize(x, size, methods[int(rng.integers(3))])
    x = np.clip(x.astype(np.float32) + rng.normal(0, float(rng.uniform(0, 5)), x.shape), 0, 255).astype(np.uint8)
    return _jpeg(x, int(rng.integers(55, 86)))


# ------------------------------------------------------------ metrics
def rgb2y(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return 16.0 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255.0


def _gmsd(ya, yb, c=170.0) -> float:
    k = np.full((2, 2), 0.25, np.float32)
    a = cv2.filter2D(ya.astype(np.float32), -1, k)[::2, ::2]
    b = cv2.filter2D(yb.astype(np.float32), -1, k)[::2, ::2]
    hx = np.array([[1, 0, -1]] * 3, np.float32) / 3.0
    hy = hx.T.copy()

    def gm(z):
        return np.sqrt(cv2.filter2D(z, -1, hx) ** 2 + cv2.filter2D(z, -1, hy) ** 2)

    ga, gb = gm(a), gm(b)
    gms = (2 * ga * gb + c) / (ga ** 2 + gb ** 2 + c)
    return float(gms.std())


def _lap_var(y) -> float:
    return float(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F).var())


def compute_metrics(sr: np.ndarray, hr: np.ndarray, shave: int = SHAVE) -> dict:
    from skimage.metrics import structural_similarity

    if shave:
        sr, hr = sr[shave:-shave, shave:-shave], hr[shave:-shave, shave:-shave]
    ys, yh = rgb2y(sr), rgb2y(hr)
    mse = float(np.mean((ys - yh) ** 2))
    psnr = 99.0 if mse < 1e-10 else 10 * math.log10(255.0 ** 2 / mse)
    ssim = float(structural_similarity(ys, yh, data_range=255.0, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))
    sharp = _lap_var(ys) / max(_lap_var(yh), 1e-6)
    return {"psnr": psnr, "ssim": ssim, "gmsd": _gmsd(ys, yh), "sharp": float(sharp)}


def detail_patch(hr: np.ndarray, ps: int = 80) -> tuple[int, int]:
    """Toạ độ (y, x) góc trên-trái của vùng nhiều chi tiết nhất — dùng cho lưới so sánh."""
    g = cv2.cvtColor(hr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = np.minimum(mag, np.percentile(mag, 99))
    score = cv2.boxFilter(mag, -1, (ps, ps))
    h, w = g.shape
    m = ps // 2
    score[:m, :] = 0
    score[h - m:, :] = 0
    score[:, :m] = 0
    score[:, w - m:] = 0
    cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(np.clip(cy - m, 0, h - ps)), int(np.clip(cx - m, 0, w - ps))


# --------------------------------------------------------- ONNX runner
def safe_pad(x, t, b, l, r):
    if t == b == l == r == 0:
        return x
    h, w = x.shape[:2]
    mode = "reflect" if max(t, b) < h and max(l, r) < w else "edge"
    return np.pad(x, ((t, b), (l, r), (0, 0)), mode=mode)


class OnnxUpscaler:
    """Bọc InferenceSession (.onnx / .ort), tự nhận dtype, layout, shape cố định/động."""

    def __init__(self, path, threads: int = 0, pad_mult: int = 8, session=None):
        if session is None:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            if threads:
                so.intra_op_num_threads = threads
            session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.sess = session
        i = self.sess.get_inputs()[0]
        shp = list(i.shape)
        if len(shp) != 4:
            raise ValueError(f"input shape không phải 4D: {shp}")
        self.in_name = i.name
        self.dtype = np.float16 if "float16" in i.type else np.float32
        self.nhwc = shp[-1] == 3 and shp[1] != 3
        hh, ww = (shp[1], shp[2]) if self.nhwc else (shp[2], shp[3])
        self.fixed = (hh, ww) if isinstance(hh, int) and isinstance(ww, int) else None
        self.pad_mult = pad_mult
        self.scale: int | None = None

    def _run(self, x: np.ndarray) -> np.ndarray:
        t = x[None] if self.nhwc else x.transpose(2, 0, 1)[None]
        y = self.sess.run(None, {self.in_name: np.ascontiguousarray(t.astype(self.dtype))})[0][0]
        if not self.nhwc:
            y = y.transpose(1, 2, 0)
        return np.clip(y.astype(np.float32), 0.0, 1.0)

    def _tiled(self, x: np.ndarray) -> np.ndarray:
        th, tw = self.fixed
        ov = 8 if min(th, tw) > 40 else 0
        sh, sw = th - 2 * ov, tw - 2 * ov
        h, w = x.shape[:2]
        nh, nw = math.ceil(h / sh), math.ceil(w / sw)
        xp = safe_pad(x, ov, nh * sh + ov - h, ov, nw * sw + ov - w)
        canvas, s = None, None
        for i in range(nh):
            for j in range(nw):
                tile = xp[i * sh:i * sh + th, j * sw:j * sw + tw]
                out = self._run(tile)
                if s is None:
                    s = out.shape[0] // th
                    canvas = np.zeros((nh * sh * s, nw * sw * s, 3), np.float32)
                core = out[ov * s:(th - ov) * s, ov * s:(tw - ov) * s]
                canvas[i * sh * s:(i + 1) * sh * s, j * sw * s:(j + 1) * sw * s] = core
        self.scale = s
        return canvas[:h * s, :w * s]

    def upscale(self, lr_u8: np.ndarray) -> np.ndarray:
        x = lr_u8.astype(np.float32) / 255.0
        h, w = x.shape[:2]
        if self.fixed:
            y = self._tiled(x)
        else:
            m = self.pad_mult
            xp = safe_pad(x, 0, (-h) % m, 0, (-w) % m)
            y = self._run(xp)
            s = max(1, round(y.shape[0] / xp.shape[0]))
            self.scale = s
            y = y[:h * s, :w * s]
        return np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)
