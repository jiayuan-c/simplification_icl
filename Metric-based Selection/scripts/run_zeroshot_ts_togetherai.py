#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Zero-shot Text Simplification with Together AI (OpenAI-compatible chat API).

Design choices:
- Same system prompt as clustering-based ICL / metric-based ICL (output-format constraint only).
- Minimal zero-shot user prompt: no metric, no strategy, no demos.
- Output: clean .txt, one sentence per line, EASSE-ready.
- Supports multiple models in one run.
"""

import argparse
import os
import time
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests


# ============================================================
# Prompt (ZERO-SHOT, FINAL)
# ============================================================
SYSTEM_PROMPT = "You are a helpful assistant that outputs only the simplified sentence."

def build_prompt_zeroshot(target_complex: str) -> str:
    src = (target_complex or "").strip()
    return (
        "Simplify the following sentence.\n\n"
        f"Complex sentence: {src}\n"
        "Simplified sentence:"
    )

# ============================================================
# Together AI config + call
# ============================================================
@dataclass
class TogetherConfig:
    base_url: str = "https://api.together.xyz/v1"
    api_key: str = ""  # or env TOGETHER_API_KEY
    temperature: float = 0.0
    max_tokens: int = 376
    top_p: Optional[float] = None
    seed: Optional[int] = None
    stop: Optional[List[str]] = None
    timeout_sec: int = 300
    retry: int = 3
    retry_sleep_sec: float = 1.0


def together_chat_generate(model: str, prompt: str, cfg: TogetherConfig) -> str:
    api_key = cfg.api_key or os.environ.get("TOGETHER_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing TOGETHER_API_KEY.")

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload: Dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }

    if cfg.top_p is not None:
        payload["top_p"] = cfg.top_p
    if cfg.seed is not None:
        payload["seed"] = cfg.seed
    if cfg.stop:
        payload["stop"] = cfg.stop

    last_err = None
    for attempt in range(1, cfg.retry + 1):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_sec)
            r.raise_for_status()
            data = r.json()
            choices = data.get("choices", [])
            if not choices:
                return ""
            return (choices[0]["message"].get("content", "") or "").strip()
        except Exception as e:
            last_err = e
            if attempt < cfg.retry:
                time.sleep(cfg.retry_sleep_sec)
            else:
                raise RuntimeError(f"Together API failed after {cfg.retry} attempts: {e}") from e

    raise RuntimeError(f"Together API failed: {last_err}")


# ============================================================
# Cleaning (EASSE-safe)
# ============================================================
CUT_PATTERNS = [
    r"\n--\s*\n",
    r"\nComplex Sentence\s*:",
    r"\nSimple Sentence\s*:",
    r"\nSentence\s*:",
    r"\nSimplified\s*:",
]

LEADING_LABELS = [
    r"^\s*Simplified\s*:\s*",
    r"^\s*Simple Sentence\s*:\s*",
]

def clean_prediction(text: str, *, max_chars: Optional[int] = None) -> str:
    t = (text or "").strip()

    for pat in LEADING_LABELS:
        t = re.sub(pat, "", t, flags=re.IGNORECASE).strip()

    cut_idx = None
    for pat in CUT_PATTERNS:
        m = re.search(pat, t, flags=re.IGNORECASE)
        if m:
            cut_idx = m.start() if cut_idx is None else min(cut_idx, m.start())
    if cut_idx is not None:
        t = t[:cut_idx].strip()

    t = " ".join(t.split())

    if max_chars is not None and max_chars > 0:
        t = t[:max_chars].rstrip()

    return t


# ============================================================
# I/O helpers
# ============================================================
def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines()

def write_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ============================================================
# Run loop
# ============================================================
def run_one_model(
    *,
    model: str,
    input_lines: List[str],
    out_path: Path,
    cfg: TogetherConfig,
    progress_every: int,
    resume: bool,
    max_out_chars: Optional[int],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds: List[str] = []
    start_idx = 0
    if resume and out_path.exists():
        preds = read_lines(out_path)
        start_idx = len(preds)
        if start_idx:
            print(f"[RESUME] {out_path.name}: {start_idx} lines")

    n = len(input_lines)
    for i in range(start_idx, n):
        src = input_lines[i].strip()
        prompt = build_prompt_zeroshot(src)

        raw = together_chat_generate(model=model, prompt=prompt, cfg=cfg)
        pred = clean_prediction(raw, max_chars=max_out_chars)
        preds.append(pred)

        if (i + 1) % progress_every == 0 or (i + 1) == n:
            write_lines(out_path, preds)
            print(f"[{model}] {i+1}/{n}")

    write_lines(out_path, preds)
    print(f"[DONE] {model} -> {out_path}")


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser("Zero-shot Text Simplification (Together AI)")

    ap.add_argument("--models", nargs="+", required=True,
                    help="Together model IDs (can pass multiple).")
    ap.add_argument("--input_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, default="zeroshot")

    ap.add_argument("--base_url", type=str, default="https://api.together.xyz/v1")
    ap.add_argument("--api_key", type=str, default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=376)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)

    ap.add_argument("--progress_every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--timeout_sec", type=int, default=300)
    ap.add_argument("--retry", type=int, default=3)
    ap.add_argument("--retry_sleep_sec", type=float, default=1.0)

    ap.add_argument("--max_out_chars", type=int, default=300)

    args = ap.parse_args()

    input_path = Path(args.input_path)
    if not input_path.exists():
        raise SystemExit(f"[ERROR] input_path not found: {input_path}")

    input_lines = read_lines(input_path)
    print(f"[INFO] Loaded {len(input_lines)} inputs")

    cfg = TogetherConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        seed=args.seed,
        timeout_sec=args.timeout_sec,
        retry=args.retry,
        retry_sleep_sec=args.retry_sleep_sec,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
        out_path = out_dir / f"{args.out_prefix}_{safe_name}.txt"

        print("\n" + "-" * 80)
        print(f"[RUN] {model}")
        print(f"[OUT] {out_path}")
        print("-" * 80)

        run_one_model(
            model=model,
            input_lines=input_lines,
            out_path=out_path,
            cfg=cfg,
            progress_every=max(1, args.progress_every),
            resume=args.resume,
            max_out_chars=args.max_out_chars,
        )

    print("\n[ALL DONE] Zero-shot finished for all models.")


if __name__ == "__main__":
    main()
