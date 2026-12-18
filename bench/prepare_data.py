"""Chuẩn bị 30 ảnh HR (crop vuông) cho một suite.

photo : DIV2K validation HR (mặc định) hoặc ảnh tự đặt vào data/photo_source/
anime : stream từ dataset Hugging Face (mặc định pepper13/anime-captions) hoặc ảnh tự đặt vào data/anime_source/
Kết quả: data/<suite>/hr/NN_*.png + data/<suite>/manifest.json (commit vào repo để mọi lần test dùng đúng cùng ảnh).
"""
import argparse
import io
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DIV2K_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def detail_score(crop: np.ndarray) -> float:
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def best_crop(img: Image.Image, size: int, rng: random.Random, tries: int = 24):
    w, h = img.size
    if min(w, h) < size:
        return None
    arr = np.array(img.convert("RGB"))
    best, best_s = None, -1.0
    for _ in range(tries):
        x, y = rng.randint(0, w - size), rng.randint(0, h - size)
        c = arr[y:y + size, x:x + size]
        s = detail_score(c)
        if s > best_s:
            best, best_s = (x, y, c), s
    return best[2], (best[0], best[1]), best_s


def download(url: str, dst: Path):
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            return
        except Exception as e:  # noqa: BLE001
            print(f"tải lỗi ({attempt + 1}/3): {e}")
    sys.exit(f"Không tải được {url}")


def iter_local(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in EXT:
            yield p.name, Image.open(p)


def iter_photo(url: str, tmp: Path):
    z = tmp / "div2k.zip"
    print("Tải", url)
    download(url, z)
    with zipfile.ZipFile(z) as zf:
        names = sorted(n for n in zf.namelist() if Path(n).suffix.lower() in EXT)
        for n in names:
            yield Path(n).name, Image.open(io.BytesIO(zf.read(n)))


def iter_anime(repos, scan: int, seed: int):
    from datasets import load_dataset

    for repo in repos:
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=300)
            count = 0
            for i, row in enumerate(ds):
                img = next((v for v in row.values() if isinstance(v, Image.Image)), None)
                if img is None:
                    continue
                yield f"{repo.replace('/', '_')}_{i:05d}", img
                count += 1
                if count >= scan:
                    break
            if count:
                return
        except Exception as e:  # noqa: BLE001
            print(f"dataset {repo} lỗi: {e!r} — thử dataset kế tiếp")
    sys.exit("Không lấy được ảnh anime từ dataset nào. Hãy đặt ảnh vào data/anime_source/ rồi chạy lại "
             "hoặc truyền --hf-dataset <repo> khác.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["photo", "anime"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--crop", type=int, default=384, help="cạnh crop HR, nên chia hết cho 2,3,4 (384 ok)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-side", type=int, default=0, help="bỏ ảnh nhỏ hơn cạnh này (mặc định: anime 768, photo = crop)")
    ap.add_argument("--min-detail", type=float, default=None, help="ngưỡng độ chi tiết (Laplacian var); mặc định photo 20, anime 5")
    ap.add_argument("--scan", type=int, default=400, help="anime: quét tối đa bấy nhiêu ảnh từ dataset")
    ap.add_argument("--photo-url", default=DIV2K_URL)
    ap.add_argument("--hf-dataset", action="append", default=[])
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out = ROOT / "data" / a.suite
    if out.exists():
        shutil.rmtree(out)
    (out / "hr").mkdir(parents=True)
    tmp = ROOT / "data" / f"{a.suite}_source_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    local = ROOT / "data" / f"{a.suite}_source"
    if local.exists() and any(p.suffix.lower() in EXT for p in local.rglob("*")):
        print("Dùng ảnh tự đặt trong", local)
        source, src_name = iter_local(local), f"local:{local.name}"
    elif a.suite == "photo":
        source, src_name = iter_photo(a.photo_url, tmp), a.photo_url
    else:
        repos = a.hf_dataset or ["pepper13/anime-captions"]
        source, src_name = iter_anime(repos, a.scan, a.seed), ",".join(repos)

    min_side = a.min_side or (768 if a.suite == "anime" else a.crop)
    min_detail = a.min_detail if a.min_detail is not None else (5.0 if a.suite == "anime" else 20.0)
    cands, seen, rej_small, rej_flat = [], 0, 0, 0
    for name, img in source:
        seen += 1
        img.load()
        if min(img.size) < a.crop:
            rej_small += 1
            continue
        res = best_crop(img, a.crop, rng)
        if res is None:
            rej_small += 1
            continue
        crop, xy, s = res
        if s < min_detail:  # bỏ ảnh quá phẳng / quá mờ
            rej_flat += 1
            continue
        cands.append((name, crop, xy, s, img.size))
    print(f"Quét {seen} ảnh: {len(cands)} hợp lệ, {rej_small} quá nhỏ (<{a.crop}px), {rej_flat} quá phẳng/mờ (detail<{min_detail})")
    if not cands:
        sys.exit("Không có ảnh nào hợp lệ -> KHÔNG ghi dữ liệu. Đổi dataset (--hf-dataset) hoặc đặt ảnh vào data/<suite>_source/.")
    # ưu tiên ảnh đủ lớn (>= min_side), thiếu thì lấy thêm ảnh nhỏ hơn
    big = [c for c in cands if min(c[4]) >= min_side]
    small = [c for c in cands if min(c[4]) < min_side]
    chosen = rng.sample(big, min(a.n, len(big)))
    if len(chosen) < a.n and small:
        print(f"Chỉ {len(big)} ảnh >= {min_side}px, bổ sung ảnh nhỏ hơn cho đủ {a.n}")
        chosen += rng.sample(small, min(a.n - len(chosen), len(small)))
    if len(chosen) < a.n:
        print(f"CẢNH BÁO: chỉ có {len(chosen)} < {a.n} ảnh")
    chosen.sort(key=lambda t: t[0])

    manifest = {"suite": a.suite, "source": src_name, "crop": a.crop, "seed": a.seed, "images": []}
    for i, (name, crop, xy, s, size) in enumerate(chosen):
        stem = Path(name).stem[:40]
        fn = f"{i:02d}_{stem}.png"
        Image.fromarray(crop).save(out / "hr" / fn)
        manifest["images"].append({"file": fn, "source_name": name, "source_size": list(size), "crop_xy": list(xy)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Đã lưu {len(chosen)} ảnh vào {out/'hr'}")


if __name__ == "__main__":
    main()
