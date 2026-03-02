#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run metric-annotated ICL text simplification with Together AI (OpenAI-compatible chat endpoint).
"""

import argparse
import json
import time
import re
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# -----------------------------
# Prompt formatting (match paper style)
# -----------------------------
def _format_score(metric_value: Any, *, decimals: int = 4) -> str:
    """Format metric_value into a compact string. Empty if None/blank/unparseable."""
    if metric_value is None:
        return ""
    s = str(metric_value).strip()
    if not s:
        return ""
    try:
        x = float(s)
        if x != x or x in (float("inf"), float("-inf")):
            return ""
        return f"{x:.{decimals}f}"
    except Exception:
        return s


def build_prompt_metric_icl(
    metric_name: str,
    demos: List[Dict[str, Any]],
    target_complex: str,
    *,
    demo_complex_key: str = "complex",
    demo_simple_key: str = "simple",
    demo_score_key: str = "metric_value",
    header_style: str = "paper",   # "paper" or "none"
    score_decimals: int = 4,
) -> str:
    metric_name = (metric_name or "").strip()
    if not metric_name:
        metric_name = "SARI"

    target_complex = (target_complex or "").strip()
    parts: List[str] = []

    if header_style == "paper":
        parts.append(
            f"Simplify the following sentences according to the provided {metric_name} score. "
            f"The {metric_name} score is a measure of how well a sentence is simplified. "
            f"The higher the {metric_name} score, the better it is simplified.\n\n"
        )

    for d in demos:
        c = str(d.get(demo_complex_key, "")).strip()
        s = str(d.get(demo_simple_key, "")).strip()
        sc_str = _format_score(d.get(demo_score_key, None), decimals=score_decimals)

        parts.append(f"Complex Sentence: {c}\n")
        parts.append(f"{metric_name} Score: {sc_str}\n")
        parts.append(f"Simple Sentence: {s}\n")
        parts.append("--\n")

    parts.append(f"Complex Sentence: {target_complex}\n")
    parts.append("Simple Sentence:")

    return "".join(parts)


# -----------------------------
# Together AI generation (OpenAI-compatible Chat Completions)
# -----------------------------
@dataclass
class TogetherConfig:
    base_url: str = "https://api.together.xyz/v1"
    api_key: str = ""                      # use env TOGETHER_API_KEY if empty
    temperature: float = 0.0
    max_tokens: int = 256                  # Ollama num_predict -> Together max_tokens
    top_p: Optional[float] = None
    seed: Optional[int] = None
    stop: Optional[List[str]] = None
    timeout_sec: int = 300
    retry: int = 3
    retry_sleep_sec: float = 1.0
    # If you want to force deterministic-ish runs:
    # (Together supports seed; exact determinism is not guaranteed across infra)
    # add other knobs if needed: repetition_penalty, frequency_penalty, etc.


def together_chat_generate(model: str, prompt: str, cfg: TogetherConfig) -> str:
    """
    Call Together OpenAI-compatible chat completions endpoint and return assistant text.

    Endpoint: POST {base_url}/chat/completions
    Auth: Authorization: Bearer <TOGETHER_API_KEY>
    Response: choices[0].message.content
    """
    api_key = cfg.api_key or os.environ.get("TOGETHER_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing Together API key. Set env TOGETHER_API_KEY or pass --api_key.")

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that outputs only the simplified sentence."},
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

            # OpenAI-compatible: choices[0].message.content
            choices = data.get("choices", [])
            if not choices:
                return ""
            msg = choices[0].get("message", {}) or {}
            out = msg.get("content", "")
            return (out or "").strip()

        except Exception as e:
            last_err = e
            if attempt < cfg.retry:
                time.sleep(cfg.retry_sleep_sec)
            else:
                raise RuntimeError(f"Together chat completion failed after {cfg.retry} attempts: {e}") from e

    raise RuntimeError(f"Together chat completion failed: {last_err}")


# -----------------------------
# I/O helpers
# -----------------------------
def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines()


def write_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _validate_demo_record(d: Dict[str, Any], *, ck: str, sk: str, mk: str) -> Tuple[bool, str]:
    missing = [k for k in (ck, sk, mk) if k not in d]
    if missing:
        return False, f"missing keys: {missing}"
    return True, ""


def load_demos_jsonl(
    demo_path: Path,
    k: int,
    *,
    demo_complex_key: str,
    demo_simple_key: str,
    demo_score_key: str,
) -> List[Dict[str, Any]]:
    demos: List[Dict[str, Any]] = []
    bad = 0
    with demo_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(demos) >= k:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ok, _ = _validate_demo_record(d, ck=demo_complex_key, sk=demo_simple_key, mk=demo_score_key)
            if not ok:
                bad += 1
            demos.append(d)

    if bad:
        print(f"[WARN] {demo_path.name}: {bad}/{len(demos)} demo lines have missing keys (still used).")
    return demos


def resolve_demo_path(demo_dir: Path, template: str, k: int) -> Path:
    fname = template.format(k=k)
    p = demo_dir / fname
    if not p.exists():
        raise FileNotFoundError(f"Demo file not found for k={k}: {p}")
    return p

# -----------------------------
# Output cleaning (critical)
# -----------------------------
_TEMPLATE_CUT_PATTERNS = [
    r"\n--\s*\n",
    r"\nComplex Sentence\s*:",
    r"\nSimple Sentence\s*:",
]

_HEADER_ECHO_PAT = re.compile(
    r"^\s*Simplify the following sentences according to the provided .*? better it is simplified\.\s*",
    flags=re.IGNORECASE | re.DOTALL,
)

_SIMPLE_PREFIX_PAT = re.compile(r"^\s*Simple Sentence\s*:\s*", flags=re.IGNORECASE)


def clean_prediction(
    text: str,
    *,
    strip_header_if_echoed: bool = True,
    max_chars: Optional[int] = None,
) -> str:
    t = (text or "").strip()

    if strip_header_if_echoed:
        t = re.sub(_HEADER_ECHO_PAT, "", t).strip()

    t = re.sub(_SIMPLE_PREFIX_PAT, "", t).strip()

    cut_idx = None
    for pat in _TEMPLATE_CUT_PATTERNS:
        m = re.search(pat, t, flags=re.IGNORECASE)
        if m:
            cut_idx = m.start() if cut_idx is None else min(cut_idx, m.start())
    if cut_idx is not None:
        t = t[:cut_idx].strip()

    t = " ".join(t.split())

    if max_chars is not None and max_chars > 0:
        t = t[:max_chars].rstrip()

    return t

# -----------------------------
# Main run loop
# -----------------------------
def run_one_k(
    *,
    model: str,
    metric_name: str,
    input_lines: List[str],
    demos: List[Dict[str, Any]],
    out_path: Path,
    cfg: TogetherConfig,
    header_style: str,
    demo_complex_key: str,
    demo_simple_key: str,
    demo_score_key: str,
    progress_every: int,
    resume: bool,
    score_decimals: int,
    strip_header_if_echoed: bool,
    max_out_chars: Optional[int],
    no_clean: bool
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_idx = 0
    preds: List[str] = []
    if resume and out_path.exists():
        existing = read_lines(out_path)
        start_idx = len(existing)
        preds = existing[:]
        if start_idx:
            print(f"[RESUME] {out_path} has {start_idx} lines; resuming.")

    n = len(input_lines)
    for i in range(start_idx, n):
        src = input_lines[i].strip()

        prompt = build_prompt_metric_icl(
            metric_name=metric_name,
            demos=demos,
            target_complex=src,
            demo_complex_key=demo_complex_key,
            demo_simple_key=demo_simple_key,
            demo_score_key=demo_score_key,
            header_style=header_style,
            score_decimals=score_decimals,
        )

        raw = together_chat_generate(model=model, prompt=prompt, cfg=cfg)
        if no_clean:
            # raw baseline: no template stripping, no cutting, no normalization
            pred = (raw or "").strip()
            # but still enforce single-line to keep EASSE alignment
            pred = pred.replace("\r", " ").replace("\n", " ").strip()
        else:
            pred = clean_prediction(
                raw,
                strip_header_if_echoed=strip_header_if_echoed,
                max_chars=max_out_chars,
            )
        preds.append(pred)

        if (i + 1) % progress_every == 0 or (i + 1) == n:
            write_lines(out_path, preds)
            print(f"[{model}] {i+1}/{n} -> {out_path.name}")

    write_lines(out_path, preds)
    print(f"[DONE] k-run finished: {out_path}")


def main():
    ap = argparse.ArgumentParser("Run metric-based ICL TS with Together AI (chat completions).")

    # Together
    ap.add_argument("--model", type=str, required=True,
                    help='e.g. "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo" or "Qwen/Qwen2.5-7B-Instruct-Turbo" (use Together model IDs)')
    ap.add_argument("--base_url", type=str, default="https://api.together.xyz/v1")
    ap.add_argument("--api_key", type=str, default="",
                    help="Together API key. If empty, read from env TOGETHER_API_KEY.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=256, help="Max new tokens to generate (Ollama num_predict equivalent).")
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)

    # Prompt
    ap.add_argument("--metric_name", type=str, default="SARI")
    ap.add_argument("--header_style", choices=["paper", "none"], default="paper")
    ap.add_argument("--score_decimals", type=int, default=4)

    # Demo file resolution + demo keys
    ap.add_argument("--demo_dir", type=str, required=True)
    ap.add_argument("--demo_template", type=str, required=True,
                    help='e.g. "asset_valid_topk_sari_loo_k{k:03d}.jsonl"')
    ap.add_argument("--demo_complex_key", type=str, default="complex")
    ap.add_argument("--demo_simple_key", type=str, default="simple")
    ap.add_argument("--demo_score_key", type=str, default="metric_value")

    # k sweep
    ap.add_argument("--ks", nargs="+", type=int, required=True)

    # Input/output
    ap.add_argument("--input_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, required=True)

    # Convenience
    ap.add_argument("--progress_every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--timeout_sec", type=int, default=300)
    ap.add_argument("--retry", type=int, default=3)
    ap.add_argument("--retry_sleep_sec", type=float, default=1.0)

    # Cleaning behavior
    ap.add_argument("--strip_header_if_echoed", action="store_true")
    ap.add_argument("--max_out_chars", type=int, default=None)
    ap.add_argument("--no_clean", action="store_true",
                    help="Disable output cleaning; still enforce single-line outputs.")

    # Stop strings
    ap.add_argument("--stop", nargs="*", default=None,
                    help="Optional stop strings. If omitted, uses safe defaults to prevent continuation.")

    args = ap.parse_args()

    ks = sorted(set(args.ks))
    if any(k < 1 for k in ks):
        raise SystemExit("[ERROR] all k must be >= 1")

    input_path = Path(args.input_path)
    demo_dir = Path(args.demo_dir)
    out_dir = Path(args.out_dir)

    if not input_path.exists():
        raise SystemExit(f"[ERROR] input_path not found: {input_path}")
    if not demo_dir.exists():
        raise SystemExit(f"[ERROR] demo_dir not found: {demo_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # SAFE default stop strings (Together supports stop sequences)
    default_stop = ["\n--\n", "\nComplex Sentence:"]
    stop = args.stop if args.stop else default_stop

    cfg = TogetherConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        seed=args.seed,
        stop=stop,
        timeout_sec=args.timeout_sec,
        retry=args.retry,
        retry_sleep_sec=args.retry_sleep_sec,
    )

    input_lines = read_lines(input_path)
    print(f"[INFO] Loaded {len(input_lines)} inputs from {input_path}")
    print(f"[INFO] Model={args.model} metric_name={args.metric_name} ks={ks}")
    print(f"[INFO] Together base_url={cfg.base_url} temperature={cfg.temperature} max_tokens={cfg.max_tokens}")
    print(f"[INFO] stop={cfg.stop}")

    for k in ks:
        demo_path = resolve_demo_path(demo_dir, args.demo_template, k)
        demos = load_demos_jsonl(
            demo_path, k,
            demo_complex_key=args.demo_complex_key,
            demo_simple_key=args.demo_simple_key,
            demo_score_key=args.demo_score_key,
        )
        if len(demos) < k:
            raise SystemExit(f"[ERROR] demo file {demo_path} has {len(demos)} usable lines, expected {k}")

        out_path = out_dir / f"{args.out_prefix}_k{k:03d}.txt"

        print("\n" + "-" * 80)
        print(f"[RUN] k={k} demo_path={demo_path.name} out={out_path.name}")
        print("-" * 80)

        run_one_k(
            model=args.model,
            metric_name=args.metric_name,
            input_lines=input_lines,
            demos=demos,
            out_path=out_path,
            cfg=cfg,
            header_style=args.header_style,
            demo_complex_key=args.demo_complex_key,
            demo_simple_key=args.demo_simple_key,
            demo_score_key=args.demo_score_key,
            progress_every=max(1, args.progress_every),
            resume=args.resume,
            score_decimals=max(0, args.score_decimals),
            strip_header_if_echoed=args.strip_header_if_echoed,
            max_out_chars=args.max_out_chars,
            no_clean=args.no_clean
        )

    print("\n[ALL DONE] Finished all k runs.")


if __name__ == "__main__":
    main()
