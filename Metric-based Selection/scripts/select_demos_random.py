#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Random demo selection for Text Simplification (seeded, reproducible).

Input: pool JSONL (one JSON per line), each line must contain at least:
  - complex (or --demo_complex_key)
  - simple  (or --demo_simple_key)

Output: one JSONL per k, containing exactly k demo records sampled WITHOUT replacement
from the pool, in a fixed order determined by --seed.

Example:
  python scripts/select_demos_random.py \
    --pool_path data/processed/asset/pools/asset_train_pool.jsonl \
    --out_dir data/processed/asset/demos_random \
    --out_prefix asset_train_random_seed42 \
    --ks 1 2 4 6 8 10 15 \
    --seed 42
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Bad JSON on line {line_no} of {path}: {e}") from e
    return items


def write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser("Select random demos (seeded) and save as JSONL per k.")
    ap.add_argument("--pool_path", type=str, required=True, help="Pool JSONL path.")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--out_prefix", type=str, required=True,
                    help='Prefix for output files, e.g. "asset_train_random_seed42"')
    ap.add_argument("--ks", nargs="+", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--demo_complex_key", type=str, default="complex")
    ap.add_argument("--demo_simple_key", type=str, default="simple")

    # Optional: filter out records with empty strings
    ap.add_argument("--drop_empty", action="store_true",
                    help="Drop records where complex/simple is blank after stripping.")

    args = ap.parse_args()

    ks = sorted(set(args.ks))
    if any(k < 1 for k in ks):
        raise SystemExit("[ERROR] all k must be >= 1")
    max_k = max(ks)

    pool_path = Path(args.pool_path)
    if not pool_path.exists():
        raise SystemExit(f"[ERROR] pool_path not found: {pool_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = read_jsonl(pool_path)
    if not pool:
        raise SystemExit(f"[ERROR] empty pool: {pool_path}")

    ck, sk = args.demo_complex_key, args.demo_simple_key

    # Validate + optionally filter
    filtered: List[Dict[str, Any]] = []
    bad = 0
    for d in pool:
        if ck not in d or sk not in d:
            bad += 1
            continue
        c = str(d.get(ck, "")).strip()
        s = str(d.get(sk, "")).strip()
        if args.drop_empty and (not c or not s):
            continue
        filtered.append(d)

    if bad:
        print(f"[WARN] dropped {bad} records missing keys: {ck}/{sk}")
    if len(filtered) < max_k:
        raise SystemExit(f"[ERROR] pool after filtering has {len(filtered)} records, but need at least {max_k}")

    rng = random.Random(args.seed)
    idxs = list(range(len(filtered)))
    rng.shuffle(idxs)

    # We create a fixed random ordering and then take prefixes for each k
    ordered = [filtered[i] for i in idxs]
    base = ordered[:max_k]

    print(f"[INFO] pool={len(pool)} filtered={len(filtered)} seed={args.seed} max_k={max_k}")
    print(f"[INFO] writing ks={ks} to {out_dir}")

    for k in ks:
        demos_k = base[:k]
        out_path = out_dir / f"{args.out_prefix}_k{k:03d}.jsonl"
        write_jsonl(out_path, demos_k)
        print(f"[OK] k={k} -> {out_path.name} ({len(demos_k)} demos)")

    print("[DONE] random demo selection finished.")


if __name__ == "__main__":
    main()