"""Gom kết quả -> out/claude_package/ (summary.md, metrics.csv, PROMPT_FOR_CLAUDE.md, grids/*.jpg) + .zip"""
import csv
import json
import math
import platform
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import DATA, RESULTS, ROOT, bicubic_up, degrade, detail_patch, hr_files, read_rgb

OUT = ROOT / "out" / "claude_package"
W = {"psnr": 0.30, "ssim": 0.30, "gmsd": 0.30, "sharp": 0.10}
PATCH, ZOOM, CHUNK, ROWS = 80, 2, 5, 4


def pct_rank(vals, higher=True):
    n = len(vals)
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: vals[i], reverse=higher)
    r = [0.0] * n
    for rank, i in enumerate(order):
        r[i] = 1 - rank / (n - 1)
    return r


def load():
    items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*/*/metrics.json"))]
    rows, fails = [], []
    for r in items:
        if r.get("error"):
            fails.append((r["suite"], r["model"], r["error"]))
            continue
        for mode, md in r["modes"].items():
            if md.get("error"):
                fails.append((r["suite"], r["model"], f"{mode}: {md['error']}"))
                continue
            if "mean" not in md:
                continue
            flags = []
            if md.get("suspect"):
                flags.append("SUSPECT(PSNR << bicubic)")
            if md.get("scale_mismatch"):
                flags.append("scale-mismatch")
            rows.append({"suite": r["suite"], "mode": mode, "scale": r["scale"], "model": r["model"],
                         "note": r.get("note", ""), "size_mb": r.get("size_mb", 0), "sec": md["sec_per_img"],
                         **md["mean"], **{"b_" + k: v for k, v in md["base_mean"].items()},
                         "flags": ",".join(flags)})
    groups = defaultdict(list)
    for x in rows:
        groups[(x["suite"], x["mode"], x["scale"])].append(x)
    for g in groups.values():
        cols = {"psnr": pct_rank([x["psnr"] for x in g]), "ssim": pct_rank([x["ssim"] for x in g]),
                "gmsd": pct_rank([x["gmsd"] for x in g], higher=False),
                "sharp": pct_rank([abs(math.log(max(x["sharp"], 1e-6))) for x in g], higher=False)}
        for i, x in enumerate(g):
            x["score"] = sum(W[k] * cols[k][i] for k in W)
        g.sort(key=lambda x: -x["score"])
    return groups, fails


def beats_bicubic(x):
    return x["psnr"] > x["b_psnr"] and x["gmsd"] < x["b_gmsd"]


def md_table(g):
    base = g[0]
    lines = ["| # | Model | Điểm | PSNR↑ | ΔPSNR | SSIM↑ | GMSD↓ | Sharp(→1) | s/ảnh | MB | Cờ |",
             "|---|---|---|---|---|---|---|---|---|---|---|",
             f"| – | *Bicubic (mốc)* | – | {base['b_psnr']:.2f} | 0 | {base['b_ssim']:.4f} | {base['b_gmsd']:.4f} | {base['b_sharp']:.2f} | – | – | |"]
    for i, x in enumerate(g, 1):
        fl = x["flags"] + ("" if beats_bicubic(x) else (", " if x["flags"] else "") + "không hơn bicubic")
        lines.append(f"| {i} | {x['model']} | {x['score']:.2f} | {x['psnr']:.2f} | {x['psnr'] - x['b_psnr']:+.2f} | "
                     f"{x['ssim']:.4f} | {x['gmsd']:.4f} | {x['sharp']:.2f} | {x['sec']:.2f} | {x['size_mb']:.1f} | {fl} |")
    return "\n".join(lines)


# ------------------------------------------------------------- grids
def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label_lines(name, width=20):
    name = name.replace("_fp16_op17", "_fp16").replace("_fp32_op17", "_fp32")
    return [name[:width], name[width:2 * width]] if len(name) > width else [name, ""]


def build_grid(suite, mode, scale, models, files, path, task=None):
    tile = PATCH * ZOOM
    hdr = 30
    n_rows = min(ROWS, len(files))
    cols = ["LR", "Bicubic"] + models + ["HR (original)"]
    canvas = Image.new("RGB", (len(cols) * tile, hdr + n_rows * tile), (20, 20, 20))
    d, f = ImageDraw.Draw(canvas), font(12)
    for c, name in enumerate(cols):
        for li, line in enumerate(label_lines(name)):
            d.text((c * tile + 4, 2 + li * 13), line, fill=(255, 255, 255), font=f)
    for r in range(n_rows):
        hr = read_rgb(files[r])
        h, w = hr.shape[:2]
        if scale > 1:
            hr = hr[:h // scale * scale, :w // scale * scale]
            h, w = hr.shape[:2]
        lr = degrade(hr, scale, "real" if mode == "task" else mode, seed=1000 + r, task=task)
        y0, x0 = detail_patch(hr, PATCH)
        imgs = [cv2.resize(lr, (w, h), interpolation=cv2.INTER_NEAREST) if lr.shape != hr.shape else lr,
                bicubic_up(lr, (w, h))]
        for mname in models:
            p = RESULTS / suite / mname / mode / f"{r:02d}.png"
            imgs.append(read_rgb(p) if p.exists() else np.zeros_like(hr))
        imgs.append(hr)
        for c, im in enumerate(imgs):
            patch = im[y0:y0 + PATCH, x0:x0 + PATCH]
            patch = cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_NEAREST)
            canvas.paste(Image.fromarray(patch), (c * tile, hdr + r * tile))
    canvas.save(path, quality=90)


def main():
    from common import load_models
    task_map = load_models()
    groups, fails = load()
    if OUT.parent.exists():
        shutil.rmtree(OUT.parent)
    (OUT / "grids").mkdir(parents=True)

    manifests = {s: json.loads((DATA / s / "manifest.json").read_text(encoding="utf-8"))
                 for s in ("photo", "anime") if (DATA / s / "manifest.json").exists()}

    # ---- summary.md
    L = ["# Kết quả benchmark upscale models (Image Toolbox)", "",
         f"Máy chạy: CPU runner GitHub ({platform.machine()}), onnxruntime CPUExecutionProvider — thời gian chỉ để so sánh tương đối.", ""]
    for s, mf in manifests.items():
        L.append(f"- **{s}**: {len(mf['images'])} ảnh HR {mf['crop']}x{mf['crop']}, nguồn `{mf['source']}`, seed {mf['seed']}")
    L += ["", "## Cách test", "",
          "- HR crop vuông -> degrade giảm độ phân giải -> model upscale về đúng kích thước HR -> so với HR gốc.",
          "- `clean`: bicubic thuần. `real`: blur nhẹ + resize ngẫu nhiên + noise + JPEG q55-85 (cùng seed cho mọi model).",
          "- Model 1x (`task`): `deblur` = blur sigma 1.2-2.0 + JPEG; `unresize` = thu 2x rồi phóng bicubic lại.",
          "- Metric trên kênh Y, cắt viền 4px: PSNR↑, SSIM↑, GMSD↓ (khác biệt gradient), Sharp = độ sắc (Laplacian) so với HR, càng gần 1 càng tốt.",
          "- **Điểm** = xếp hạng phần trăm trong cùng nhóm (PSNR 0.3, SSIM 0.3, GMSD 0.3, Sharp 0.1). Chỉ so sánh model cùng nhóm scale/mode.",
          "- PSNR/SSIM thiên về ảnh mượt; model GAN (Real-ESRGAN, UltraSharp...) thường điểm thấp nhưng nhìn đẹp hơn -> phải xem lưới ảnh `grids/`.",
          ""]
    csv_rows = []
    for (suite, mode, scale) in sorted(groups):
        g = groups[(suite, mode, scale)]
        L += [f"## {suite.upper()} — x{scale} — mode `{mode}`", "", md_table(g), ""]
        useless = [x["model"] for x in g if not beats_bicubic(x)]
        if useless:
            L.append(f"Không hơn bicubic ở cả PSNR và GMSD: {', '.join(useless)}")
            L.append("")
        csv_rows += g
    if fails:
        L += ["## Model lỗi / không chạy được", ""]
        L += [f"- `{s}/{m}`: {e}" for s, m, e in fails]
        L.append("")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")

    # ---- csv
    if csv_rows:
        keys = ["suite", "mode", "scale", "model", "score", "psnr", "ssim", "gmsd", "sharp", "b_psnr", "b_ssim",
                "b_gmsd", "b_sharp", "sec", "size_mb", "flags", "note"]
        with open(OUT / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(csv_rows)

    # ---- grids
    n = 0
    for (suite, mode, scale) in sorted(groups):
        g = groups[(suite, mode, scale)]
        files = hr_files(suite)
        names = [x["model"] for x in g]
        for ci in range(0, len(names), CHUNK):
            n += 1
            part = ci // CHUNK + 1
            task = next((x.get("task") for x in task_map if x["name"] == names[0]), None)
            build_grid(suite, mode, scale, names[ci:ci + CHUNK], files,
                       OUT / "grids" / f"{n:02d}_{suite}_x{scale}_{mode}_part{part}.jpg", task)


    # ---- ảnh full từng model (+ tham chiếu HR / LR / bicubic)
    n_img = 0
    for (suite, mode, scale), g in sorted(groups.items()):
        files = hr_files(suite)
        for x in g:
            src = RESULTS / suite / x["model"] / mode
            for png in sorted(src.glob("*.png")):
                dst = OUT / "outputs" / suite / x["model"] / mode / png.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(png, dst)
                n_img += 1
        ref = OUT / "outputs" / suite / "_reference"
        ref.mkdir(parents=True, exist_ok=True)
        task = next((m.get("task") for m in task_map if m["name"] == g[0]["model"]), None)
        ns = max((len(list((RESULTS / suite / x["model"] / mode).glob("*.png"))) for x in g), default=0)
        for r in range(min(ns, len(files))):
            hr = read_rgb(files[r])
            h, w = hr.shape[:2]
            if scale > 1:
                hr = hr[:h // scale * scale, :w // scale * scale]
                h, w = hr.shape[:2]
            lr = degrade(hr, scale, "real" if mode == "task" else mode, seed=1000 + r, task=task)
            Image.fromarray(hr).save(ref / f"HR_{r:02d}.png")
            Image.fromarray(lr).save(ref / f"LR_x{scale}_{mode}_{r:02d}.png")
            Image.fromarray(bicubic_up(lr, (w, h))).save(ref / f"Bicubic_x{scale}_{mode}_{r:02d}.png")

    # ---- prompt
    (OUT / "PROMPT_FOR_CLAUDE.md").write_text(PROMPT, encoding="utf-8")
    zp = OUT.parent / "claude_package.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(OUT.parent))
    print(f"Xong: {zp} ({n} lưới ảnh, {n_img} ảnh full, {len(csv_rows)} dòng metric, {len(fails)} lỗi)")


PROMPT = """# Prompt gửi Claude

Mình vừa benchmark các model upscale của app Image Toolbox (T8RIN/imagetoolbox-models).
Đính kèm: `summary.md` (bảng số liệu), `metrics.csv`, và các ảnh trong `grids/`
(thư mục `outputs/<suite>/<model>/<mode>/` có ảnh full từng model, `_reference/` có HR/LR/Bicubic;
mỗi lưới: cột LR | Bicubic | các model (xếp theo điểm giảm dần) | HR gốc; mỗi hàng là 1 ảnh, crop vùng nhiều chi tiết nhất, phóng 2x nearest).

Hãy:
1. Đọc `summary.md`, rồi XEM TỪNG ảnh lưới để đánh giá bằng mắt: độ sắc nét thật, artifact, halo/viền, màu lệch,
   da/mặt bị sáp, texture bị "vẽ lại", nét anime có bị méo/đứt, chữ có đọc được không.
2. Với mỗi nhóm (suite × scale × mode): model nào XỨNG ĐÁNG giữ lại, model nào nên bỏ (kém bicubic, trùng vai trò mà tệ hơn, lỗi, quá nặng so với chất lượng).
   Model chuyên dụng (Text2HD, VHS2HD, LiveAction, DeBlur, UnResize...) chỉ đánh giá theo đúng vai trò của chúng.
3. Đừng tin điểm số một cách máy móc: PSNR/SSIM thưởng cho ảnh mượt, GAN thường bị chấm thấp dù nhìn đẹp.
   Nếu số liệu và mắt nhìn mâu thuẫn, nói rõ và chọn theo mắt nhìn.
4. Kết luận: danh sách model nên giữ (kèm lý do 1 dòng), danh sách nên loại, và bộ tối thiểu cho app điện thoại
   (cân nhắc cả s/ảnh và MB). Anime kết luận riêng.
"""

if __name__ == "__main__":
    main()
