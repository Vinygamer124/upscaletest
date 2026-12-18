"""Sinh matrix (suite x model) cho workflow benchmark."""
import argparse
import json
import os
import sys

from common import DATA, load_models

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="both")
ap.add_argument("--only", default="")
a = ap.parse_args()

suites = ["photo", "anime"] if a.suite == "both" else [a.suite]
only = {s.strip() for s in a.only.split(",") if s.strip()}
for s in suites:
    if not list((DATA / s / "hr").glob("*.png")):
        sys.exit(f"Thiếu data/{s}/hr — hãy chạy workflow '01 - Setup data' trước.")

include = [
    {"suite": s, "model": m["name"]}
    for s in suites for m in load_models()
    if s in m["suites"] and (not only or m["name"] in only)
]
if not include:
    sys.exit("Không có model nào khớp bộ lọc.")
line = "matrix=" + json.dumps({"include": include})
print(line)
if os.environ.get("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(line + "\n")
