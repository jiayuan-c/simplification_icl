#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Select global top-k (c, r_i) demonstration pairs from a scored pool JSONL.

Designed for sweeping many k values (e.g., 1..15) conveniently.

Input pool example (one JSON per line):
{
  "dataset":"asset",
  "split":"valid",
  "sid": 12,
  "ref_id": 3,
  "complex": "...",
  "simple": "...",
  "refs_all": [...],
  "score": {"sari_loo": 38.72, "cr": 1.34, "bp": 0.88}
}

Outputs:
- One JSONL file per k (by default):
  out_dir/asset_valid_topk_sari_loo_k003.jsonl
Each line is one chosen demo:
{
  "rank": 1,
  "dataset": "asset",
  "split": "valid",
  "sid": 12,
  "ref_id": 3,
  "complex": "...",
  "simple": "...",
  "metric_key": "score.sari_loo",
  "metric_value": 38.72
}

Notes:
- This is global top-k across the entire dev pool (not per-sentence).
- Includes basic filters & dedup to avoid trivial duplicates.
"""

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# -------------------------
# helpers
# -------------------------
def get_by_dotted_key(d: Dict[str, Any], dotted: str) -> Optional[Any]:
    """
    Get nested value by dotted key, e.g. "score.sari_loo".
    Returns None if missing.
    """
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def norm_text(s: str) -> str:
    """
    Normalize for dedup: strip + collapse whitespace + lowercase.
    """
    s = (s or "").strip()
    s = " ".join(s.split())
    return s.lower()


def is_finite_number(x: Any) -> bool:
    try:
        v = float(x)
        return math.isfinite(v)
    except Exception:
        return False


@dataclass
class Demo:
    dataset: str
    split: str
    sid: int
    ref_id: int
    complex: str
    simple: str
    metric_value: float


# -------------------------
# loading & filtering
# -------------------------
def iter_pool(pool_path: Path) -> Iterable[Dict[str, Any]]:
    with pool_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                raise ValueError(f"Bad JSON on line {line_no} in {pool_path}: {e}") from e


def passes_filters(
    complex_sent: str,
    simple_sent: str,
    *,
    min_simple_len: int,
    min_change: bool,
    drop_if_identical: bool,
) -> bool:
    c = (complex_sent or "").strip()
    s = (simple_sent or "").strip()

    if not c or not s:
        return False

    if len(s) < min_simple_len:
        return False

    if drop_if_identical and norm_text(c) == norm_text(s):
        return False

    if min_change:
        # require at least some surface change (very cheap heuristic)
        # this is stronger than drop_if_identical: it discourages near-copies
        if norm_text(c) == norm_text(s):
            return False

    return True

from collections import defaultdict

def build_candidate_list(
    pool_path: Path,
    metric_key: str,
    *,
    min_simple_len: int,
    min_change: bool,
    drop_if_identical: bool,
    dedup_by_simple: bool,
    dedup_by_pair: bool,
    max_per_sid: int,
    verbose: bool,
) -> List[Demo]:
    n_total = 0
    n_missing_metric = 0
    n_filtered = 0
    n_bad_metric = 0

    seen_simple = set()
    seen_pair = set()

    by_sid = defaultdict(list)

    for rec in iter_pool(pool_path):
        n_total += 1

        dataset = str(rec.get("dataset", "unknown"))
        split = str(rec.get("split", "unknown"))
        sid = int(rec.get("sid", -1))
        ref_id = int(rec.get("ref_id", -1))
        complex_sent = str(rec.get("complex", ""))
        simple_sent = str(rec.get("simple", ""))

        # basic text filters
        if not passes_filters(
            complex_sent,
            simple_sent,
            min_simple_len=min_simple_len,
            min_change=min_change,
            drop_if_identical=drop_if_identical,
        ):
            n_filtered += 1
            continue

        # metric value
        mv = get_by_dotted_key(rec, metric_key)
        if mv is None:
            n_missing_metric += 1
            continue
        if not is_finite_number(mv):
            n_bad_metric += 1
            continue
        mv_f = float(mv)

        # dedup rules
        if dedup_by_simple:
            key_s = norm_text(simple_sent)
            if key_s in seen_simple:
                continue
            seen_simple.add(key_s)

        if dedup_by_pair:
            key_p = (norm_text(complex_sent), norm_text(simple_sent))
            if key_p in seen_pair:
                continue
            seen_pair.add(key_p)

        by_sid[sid].append(
            Demo(
                dataset=dataset,
                split=split,
                sid=sid,
                ref_id=ref_id,
                complex=complex_sent,
                simple=simple_sent,
                metric_value=mv_f,
            )
        )

    candidates: List[Demo] = []

    for sid, demos in by_sid.items():
        demos.sort(key=lambda d: d.metric_value, reverse=True)
        candidates.extend(demos[:max_per_sid])

    # sort desc by metric
    candidates.sort(key=lambda d: d.metric_value, reverse=True)

    if verbose:
        print(f"[INFO] Read pool: {pool_path}")
        print(f"[INFO] Total lines: {n_total}")
        print(f"[INFO] Filtered (text rules): {n_filtered}")
        print(f"[INFO] Missing metric '{metric_key}': {n_missing_metric}")
        print(f"[INFO] Bad metric (non-finite): {n_bad_metric}")
        print(f"[INFO] Candidates kept: {len(candidates)}")
        if candidates:
            print(f"[INFO] Top-1 metric_value: {candidates[0].metric_value:.4f}")

    return candidates


# -------------------------
# selection & writing
# -------------------------
def parse_ks(args) -> List[int]:
    if args.ks:
        ks = [int(k) for k in args.ks]
    else:
        start, end = int(args.k_range[0]), int(args.k_range[1])
        if start < 1 or end < 1 or end < start:
            raise ValueError("--k_range must be two ints with 1 <= start <= end")
        ks = list(range(start, end + 1))

    # unique & sorted
    ks = sorted(set(ks))
    if any(k < 1 for k in ks):
        raise ValueError("All k must be >= 1 (zero-shot should be handled separately)")
    return ks


def metric_suffix(metric_key: str) -> str:
    # "score.sari_loo" -> "sari_loo"
    return metric_key.split(".")[-1].strip().lower().replace("-", "_")


def write_demos_jsonl(
    out_path: Path,
    demos: List[Demo],
    *,
    metric_key: str,
    order: str,
    seed: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rank, d in enumerate(demos, start=1):
            rec = {
                "rank": rank,
                "dataset": d.dataset,
                "split": d.split,
                "sid": d.sid,
                "ref_id": d.ref_id,
                "complex": d.complex,
                "simple": d.simple,
                "metric_key": metric_key,
                "metric_value": d.metric_value,
                "order": order,
                "seed": seed if order == "random" else None,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser("Select global top-k demos from scored pool")
    ap.add_argument("--pool_path", type=str, required=True, help="Path to scored pool jsonl")
    ap.add_argument("--out_dir", type=str, default="data/processed/asset/demos", help="Output directory for demo files")
    ap.add_argument("--metric_key", type=str, default="score.sari_loo",
                    help="Dotted key for metric value, e.g. score.sari_loo | score.cr | score.bp")

    group = ap.add_mutually_exclusive_group(required=False)
    group.add_argument("--ks", nargs="+", help="Explicit list of k values (>=1), e.g. --ks 1 3 5 10 15")
    group.add_argument("--k_range", nargs=2, default=[1, 15], help="Inclusive range: start end (>=1), e.g. --k_range 1 15")

    ap.add_argument("--order", choices=["score", "random"], default="score",
                    help="How to order demos inside the prompt. 'score' keeps sorted order; "
                         "'random' shuffles the selected top-k set.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for --order random")

    # filters / dedup
    ap.add_argument("--min_simple_len", type=int, default=5, help="Drop demos with very short simplified sentence")
    ap.add_argument("--drop_if_identical", action="store_true", help="Drop if normalized complex==simple")
    ap.add_argument("--min_change", action="store_true",
                    help="Require at least some surface change (cheap heuristic). "
                         "Often keep False if you already drop identical.")
    ap.add_argument("--dedup_by_simple", action="store_true",
                    help="Deduplicate by simplified sentence text (recommended)")
    ap.add_argument("--dedup_by_pair", action="store_true",
                    help="Deduplicate by (complex, simple) pair (usually harmless to enable too)")
    ap.add_argument("--max_per_sid", type=int, default=1,
                    help="Max demos to keep per sid (complex sentence). Use 1 to avoid multi-ref duplicates.")

    ap.add_argument("--prefix", type=str, default="", help="Optional filename prefix")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pool_path = Path(args.pool_path)
    out_dir = Path(args.out_dir)
    ks = parse_ks(args)

    # Load + filter + sort candidates once (important for sweeping many ks)
    candidates = build_candidate_list(
        pool_path,
        args.metric_key,
        min_simple_len=args.min_simple_len,
        min_change=args.min_change,
        drop_if_identical=args.drop_if_identical,
        dedup_by_simple=args.dedup_by_simple,
        dedup_by_pair=args.dedup_by_pair,
        max_per_sid=args.max_per_sid,
        verbose=True if args.verbose else True,  # keep basic stats always useful
    )

    if not candidates:
        raise SystemExit("[ERROR] No candidates left after filtering. Try relaxing filters/dedup.")

    # Determine dataset/split for naming (assume pool is consistent)
    dataset = candidates[0].dataset
    split = candidates[0].split
    m_suf = metric_suffix(args.metric_key)

    rng = random.Random(args.seed)

    for k in ks:
        if k > len(candidates):
            print(f"[WARN] k={k} > #candidates={len(candidates)}; will use k={len(candidates)} instead.")
            k_eff = len(candidates)
        else:
            k_eff = k

        selected = candidates[:k_eff].copy()

        if args.order == "random":
            rng.shuffle(selected)

        fname = f"{args.prefix}{dataset}_{split}_topk_{m_suf}_k{k_eff:03d}.jsonl"
        out_path = out_dir / fname
        write_demos_jsonl(
            out_path,
            selected,
            metric_key=args.metric_key,
            order=args.order,
            seed=args.seed,
        )
        print(f"[OK] Wrote k={k_eff} demos -> {out_path}")

    print("[DONE] Demo selection finished.")


if __name__ == "__main__":
    main()
