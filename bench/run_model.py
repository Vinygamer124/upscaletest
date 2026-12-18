"""Chạy 1 model trên 1 suite: degrade -> upscale -> metric. Ghi results/<suite>/<model>/metrics.json."""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from common import (HF_BASE, MODEL_CACHE, RESULTS, OnnxUpscaler, bicubic_up, compute_metrics,
                    degrade, hr_files, load_models, read_rgb, save_rgb)

KEYS = ["psnr", "ssim", "gmsd", "sharp"]


def ensure_model(m: dict) -> Path:
    MODEL_CACHE.mkdir(exist_ok=True)
    dst = MODEL_CACHE / Path(m["path"]).name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    url = HF_BASE + m["path"]
    last = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            return dst
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"tải model lỗi: {last!r}")


def mean(rows, key=None, sub=None):
    vals = [(r[sub][key] if sub else r[key]) for r in rows]
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--modes", default="clean,real")
    ap.add_argument("--samples", type=int, default=6, help="số ảnh output lưu lại để dựng lưới so sánh")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    m = next((x for x in load_models() if x["name"] == a.model), None)
    if m is None:
        sys.exit(f"Không có model {a.model} trong models.json")
    files = hr_files(a.suite, a.n)
    if not files:
        sys.exit(f"data/{a.suite}/hr trống")

    out_dir = RESULTS / a.suite / m["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = m["scale"]
    res = {"model": m["name"], "suite": a.suite, "scale": scale, "task": m.get("task"), "note": m.get("note", ""),
           "images": len(files), "modes": {}}

    def finish():
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    try:
        path = ensure_model(m)
        res["size_mb"] = round(path.stat().st_size / 1e6, 2)
        runner = OnnxUpscaler(path, threads=a.threads, pad_mult=m.get("pad_mult", 8))
        res["fixed_input"] = list(runner.fixed) if runner.fixed else None
        res["dtype"] = str(np.dtype(runner.dtype))
    except Exception as e:  # noqa: BLE001
        res["error"] = f"load: {e!r}"
        print("LỖI", res["error"])
        finish()
        return

    modes = ["task"] if scale == 1 else [x.strip() for x in a.modes.split(",") if x.strip()]
    for mode in modes:
        rows, times, md = [], [], {}
        for idx, f in enumerate(files):
            hr = read_rgb(f)
            if scale > 1:
                h, w = hr.shape[:2]
                hr = hr[:h // scale * scale, :w // scale * scale]
            h, w = hr.shape[:2]
            lr = degrade(hr, scale, "real" if mode == "task" else mode, seed=1000 + idx, task=m.get("task"))
            try:
                t0 = time.perf_counter()
                sr = runner.upscale(lr)
                times.append(time.perf_counter() - t0)
            except Exception as e:  # noqa: BLE001
                md["error"] = f"infer ảnh {idx}: {e!r}"
                print("LỖI", md["error"])
                break
            if sr.shape != hr.shape:
                md["scale_mismatch"] = f"out {sr.shape[1]}x{sr.shape[0]} vs HR {w}x{h} (scale thực {runner.scale})"
                sr = cv2.resize(sr, (w, h), interpolation=cv2.INTER_CUBIC)
            met = compute_metrics(sr, hr)
            base = compute_metrics(bicubic_up(lr, (w, h)), hr)
            rows.append({"image": f.name, **met, "base": base, "sec": times[-1]})
            if idx < a.samples:
                save_rgb(sr, out_dir / mode / f"{idx:02d}.png")
        if rows and "error" not in md:
            md["mean"] = {k: mean(rows, k) for k in KEYS}
            md["base_mean"] = {k: mean(rows, k, "base") for k in KEYS}
            md["sec_per_img"] = float(st.median(times))
            md["suspect"] = md["mean"]["psnr"] < md["base_mean"]["psnr"] - 6.0
            md["per_image"] = rows
        res["modes"][mode] = md
        if "mean" in md:
            print(f"[{a.suite}/{m['name']}/{mode}] PSNR {md['mean']['psnr']:.2f} (bicubic {md['base_mean']['psnr']:.2f}) "
                  f"SSIM {md['mean']['ssim']:.4f} GMSD {md['mean']['gmsd']:.4f} {md['sec_per_img']:.2f}s/ảnh")
    res["actual_scale"] = runner.scale
    finish()


if __name__ == "__main__":
    main()
