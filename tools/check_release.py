"""Pre-push scan: make sure no training code, weights, data or internal paths ship.

Usage: python tools/check_release.py
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SELF = pathlib.Path(__file__).resolve()

BAD_NAMES = [
    r"^train[_\-]", r"[_\-]train\.py$", r"^distill[_\-]", r"grpo",
    r"^run_ablation", r"\.bak", r"\.(pt|ckpt|pth|safetensors|bin|mp4|csv|jsonl)$",
]
BAD_CONTENT = [
    r"/apdcephfs/", r"/dockerdata/", r"/dev/shm/", r"/asset/", r"s3://",
    r"AKIA[0-9A-Z]{8,}", r"Anonymous", r"CVPR 2027", r"under review",
    r"double-blind", r"CONFIDENTIAL REVIEW", r"helix-code", r"helix-asset",
]

TEXT_SUFFIX = {".py", ".sh", ".md", ".txt", ".example", ".yaml", ".yml", ".cfg", ".ini"}


def main() -> int:
    problems = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.resolve() == SELF:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(part.startswith(".") and part != ".gitignore" for part in p.relative_to(ROOT).parts):
            continue
        for pat in BAD_NAMES:
            if re.search(pat, p.name, re.I):
                problems.append(f"excluded artefact: {rel}")
                break
        if p.suffix in TEXT_SUFFIX or p.name.endswith(".example") or p.suffix == "":
            try:
                s = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for pat in BAD_CONTENT:
                if re.search(pat, s, re.I):
                    problems.append(f"excluded string {pat!r}: {rel}")
    if problems:
        print("RELEASE CHECK FAILED")
        for x in problems:
            print(" -", x)
        return 1
    print("RELEASE CHECK OK: no training artefacts, weights, data or internal paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())
