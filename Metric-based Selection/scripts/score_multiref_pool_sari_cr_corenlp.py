#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
score_multiref_pool_sari_cr.py

Build a multi-reference candidate pool with:
- leave-one-out SARI (sari_loo)
- compression ratio (cr)

"Clean" tokenization policy (no double-tokenization risk):

ASSET (English):
  - If --prefer_easse: pass RAW strings to EASSE (EASSE handles its own English tokenization).
  - For CR (and fallback SARI), we still tokenize locally (default: Moses via sacremoses).

MCTS (Chinese):
  - Tokenize with Stanford CoreNLP (recommended for strict reproduction).
  - If --prefer_easse: pass whitespace-tokenized strings (from CoreNLP tokens) to EASSE.
    (EASSE is used as the scorer; tokenization is done by CoreNLP.)

Expected flat-file inputs (recommended):
  data/processed/<dataset>/<dataset>.<split>.orig
  data/processed/<dataset>/<dataset>.<split>.simp.*

Examples:
  data/processed/asset/asset.train.orig
  data/processed/asset/asset.train.simp.0 ...
  data/processed/mcts/mcts.train.orig
  data/processed/mcts/mcts.train.simp.0 ... (usually 5 refs)

Output (default):
  data/processed/<dataset>/pools/<dataset>_<split>_pool_scored_sari_cr.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional


# -------------------------
# Tokenizers (for CR + fallback SARI)
# -------------------------
def tokenize_whitespace(text: str) -> List[str]:
    text = (text or "").strip()
    return [] if not text else text.split()


def tokenize_moses_en(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    try:
        from sacremoses import MosesTokenizer  # type: ignore
        mt = MosesTokenizer(lang="en")
        return mt.tokenize(text, return_str=False)
    except Exception:
        return text.split()


def tokens_to_ws(tokens: List[str]) -> str:
    """Convert tokens to whitespace-separated string (what EASSE expects when you pre-tokenize)."""
    return " ".join(tokens)


# -------------------------
# Stanford CoreNLP tokenizer (HTTP server)
# -------------------------
def _corenlp_request(
    corenlp_url: str,
    text: str,
    timeout_sec: int = 300,
    retry: int = 3,
    retry_sleep_sec: float = 1.0,
) -> Dict[str, Any]:
    try:
        import requests  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing dependency 'requests'. Install via: pip install requests") from e

    props = {
        "annotators": "tokenize,ssplit",
        "outputFormat": "json",
        # Treat each line as a sentence => line-level tokenization
        "ssplit.eolonly": "true",
    }

    last_ex: Optional[Exception] = None
    for i in range(retry):
        try:
            r = requests.post(
                corenlp_url,
                params={"properties": json.dumps(props, ensure_ascii=False)},
                data=text.encode("utf-8"),
                headers={"Content-Type": "text/plain; charset=utf-8"},
                timeout=timeout_sec,
            )
            r.raise_for_status()
            return r.json()
        except Exception as ex:
            last_ex = ex
            if i < retry - 1:
                time.sleep(retry_sleep_sec)
    assert last_ex is not None
    raise last_ex


def corenlp_tokenize_lines(
    lines: List[str],
    corenlp_url: str,
    batch_size: int = 64,
    timeout_sec: int = 300,
    retry: int = 3,
    retry_sleep_sec: float = 1.0,
) -> List[List[str]]:
    """
    Tokenize a list of lines using a running CoreNLP server.
    We batch lines joined by '\\n' and set ssplit.eolonly=true so each line becomes one sentence.
    """
    out: List[List[str]] = []
    idx = 0
    sentinel = "__EMPTY_LINE__"

    while idx < len(lines):
        batch = lines[idx: idx + batch_size]
        safe_batch = [ln if (ln or "").strip() else sentinel for ln in batch]
        doc = "\n".join(safe_batch)

        data = _corenlp_request(
            corenlp_url=corenlp_url,
            text=doc,
            timeout_sec=timeout_sec,
            retry=retry,
            retry_sleep_sec=retry_sleep_sec,
        )
        sentences = data.get("sentences", [])

        # If CoreNLP didn't return 1 sentence per line, fall back to per-line requests (slower but correct)
        if len(sentences) != len(batch):
            for ln in batch:
                if not (ln or "").strip():
                    out.append([])
                    continue
                one = _corenlp_request(
                    corenlp_url=corenlp_url,
                    text=ln,
                    timeout_sec=timeout_sec,
                    retry=retry,
                    retry_sleep_sec=retry_sleep_sec,
                )
                one_sents = one.get("sentences", [])
                toks = [t["word"] for t in one_sents[0].get("tokens", [])] if one_sents else []
                out.append([] if toks == [sentinel] else toks)
            idx += batch_size
            continue

        for s in sentences:
            toks = [t["word"] for t in s.get("tokens", [])]
            out.append([] if toks == [sentinel] else toks)

        idx += batch_size

    return out


# -------------------------
# CR
# -------------------------
def compression_ratio_tokens(source_tokens: List[str], pred_tokens: List[str]) -> float:
    denom = max(1, len(pred_tokens))
    return len(source_tokens) / denom


# -------------------------
# Fallback SARI (token-based)
# -------------------------
def _ngrams(tokens: List[str], n: int) -> List[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _f1(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def sari_sentence_fallback_tokens(
    source_tokens: List[str],
    pred_tokens: List[str],
    refs_tokens: List[List[str]],
    max_gram: int = 4
) -> float:
    """
    Token-based SARI (Xu et al., 2016). Returns [0,100].
    SARI = (F1_add + F1_keep + P_del) / 3 averaged over n=1..4
    """
    total_add = 0.0
    total_keep = 0.0
    total_del = 0.0

    for n in range(1, max_gram + 1):
        s_ngr = set(_ngrams(source_tokens, n))
        p_ngr = set(_ngrams(pred_tokens, n))
        r_list = [set(_ngrams(rt, n)) for rt in refs_tokens]
        r_union = set().union(*r_list) if r_list else set()

        # ADD
        add_p = p_ngr - s_ngr
        add_r = r_union - s_ngr
        add_good = add_p & add_r
        add_prec = 0.0 if not add_p else len(add_good) / len(add_p)
        add_rec = 0.0 if not add_r else len(add_good) / len(add_r)
        add_f1 = _f1(add_prec, add_rec)

        # KEEP
        keep_p = p_ngr & s_ngr
        keep_r = r_union & s_ngr
        keep_good = keep_p & keep_r
        keep_prec = 0.0 if not keep_p else len(keep_good) / len(keep_p)
        keep_rec = 0.0 if not keep_r else len(keep_good) / len(keep_r)
        keep_f1 = _f1(keep_prec, keep_rec)

        # DELETE (precision only)
        del_p = s_ngr - p_ngr
        del_r = s_ngr - r_union
        del_good = del_p & del_r
        del_prec = 0.0 if not del_p else len(del_good) / len(del_p)

        total_add += add_f1
        total_keep += keep_f1
        total_del += del_prec

    sari = (total_add + total_keep + total_del) / (3 * max_gram)
    return sari * 100.0


# -------------------------
# EASSE SARI (clean policy)
# -------------------------
def sari_sentence_easse_clean(
    dataset: str,
    source_raw: str,
    pred_raw: str,
    refs_raw: List[str],
    source_tokens: Optional[List[str]] = None,
    pred_tokens: Optional[List[str]] = None,
    refs_tokens: Optional[List[List[str]]] = None,
) -> Optional[float]:
    """
    Clean policy:
      - asset: pass RAW strings to EASSE (avoid double tokenization)
      - mcts : pass whitespace-tokenized strings built from CoreNLP tokens
    Uses EASSE 0.2.x corpus_sari API (single sentence -> wrap as lists).
    """
    try:
        from easse.sari import corpus_sari  # type: ignore
    except Exception:
        return None

    try:
        if dataset == "asset":
            return float(
                corpus_sari(
                    orig_sents=[source_raw],
                    sys_sents=[pred_raw],
                    refs_sents=[[r] for r in refs_raw],
                )
            )

        if dataset == "mcts":
            if source_tokens is None or pred_tokens is None or refs_tokens is None:
                return None
            source_ws = tokens_to_ws(source_tokens)
            pred_ws = tokens_to_ws(pred_tokens)
            refs_ws = [tokens_to_ws(t) for t in refs_tokens]
            return float(
                corpus_sari(
                    orig_sents=[source_ws],
                    sys_sents=[pred_ws],
                    refs_sents=[[r] for r in refs_ws],
                )
            )

        return None
    except Exception:
        return None


# -------------------------
# Data loader (flat files)
# -------------------------
def load_multiref_split(data_dir: Path, dataset: str, split: str) -> Dict[str, Any]:
    orig_path = data_dir / f"{dataset}.{split}.orig"
    if not orig_path.exists():
        raise FileNotFoundError(f"Missing orig file: {orig_path}")

    simp_paths = sorted(data_dir.glob(f"{dataset}.{split}.simp.*"))
    if not simp_paths:
        raise FileNotFoundError(f"No simp files found: {data_dir}/{dataset}.{split}.simp.*")

    origs = orig_path.read_text(encoding="utf-8").splitlines()
    refs_cols = [p.read_text(encoding="utf-8").splitlines() for p in simp_paths]

    for idx, col in enumerate(refs_cols):
        if len(col) != len(origs):
            raise ValueError(
                f"Length mismatch: {simp_paths[idx].name} has {len(col)} lines, "
                f"but orig has {len(origs)} lines."
            )

    data = []
    for i, orig in enumerate(origs):
        refs = [refs_cols[j][i] for j in range(len(refs_cols))]
        data.append({"sid": i, "orig": orig, "refs": refs})

    return {
        "dataset": dataset,
        "split": split,
        "n_sents": len(data),
        "n_refs": len(simp_paths),
        "simp_paths": [str(p) for p in simp_paths],
        "data": data,
    }


def write_lines(path: Path, lines: List[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, choices=["asset", "mcts"])
    ap.add_argument("--split", type=str, default="train", help="train/dev/test")
    ap.add_argument("--data_dir", type=str, default=None, help="Default: data/processed/<dataset>")
    ap.add_argument("--out_path", type=str, default=None)
    ap.add_argument("--max_gram", type=int, default=4)

    # Tokenizer used for CR + fallback SARI (NOT necessarily for EASSE)
    ap.add_argument(
        "--tokenizer",
        type=str,
        default="auto",
        choices=["auto", "moses", "whitespace", "corenlp"],
        help="For strict MCTS reproduction use --tokenizer corenlp. For ASSET default is moses.",
    )

    # CoreNLP settings (only when --tokenizer corenlp)
    ap.add_argument("--corenlp_url", type=str, default="http://localhost:9000")
    ap.add_argument("--corenlp_batch_size", type=int, default=64)
    ap.add_argument("--timeout_sec", type=int, default=300)
    ap.add_argument("--retry", type=int, default=3)
    ap.add_argument("--retry_sleep_sec", type=float, default=1.0)

    # EASSE SARI (clean policy)
    ap.add_argument(
        "--prefer_easse",
        action="store_true",
        help="Use EASSE SARI when available (clean policy: asset raw -> EASSE; mcts CoreNLP tokens -> EASSE).",
    )

    # Optional: write tokenized cache files (*.tok) into data_dir
    ap.add_argument(
        "--write_tok_cache",
        action="store_true",
        help="Write <dataset>.<split>.*.tok files (whitespace tokenized) into data_dir.",
    )

    args = ap.parse_args()

    dataset = args.dataset
    data_dir = Path(args.data_dir) if args.data_dir else Path("data/processed") / dataset

    if args.out_path:
        out_path = Path(args.out_path)
    else:
        out_path = data_dir / "pools" / f"{dataset}_{args.split}_pool_scored_sari_cr.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pack = load_multiref_split(data_dir, dataset, args.split)
    rows = pack["data"]
    n_sents = pack["n_sents"]
    n_refs = pack["n_refs"]

    print(f"[INFO] Loaded {dataset.upper()}-{args.split}: {n_sents} sentences, {n_refs} refs/sent")
    print(f"[INFO] data_dir={data_dir}")
    print(f"[INFO] out_path={out_path}")

    # Decide tokenizer for CR + fallback SARI
    tok_mode = args.tokenizer
    if tok_mode == "auto":
        tok_mode = "moses" if dataset == "asset" else "corenlp"

    orig_lines = [r["orig"] for r in rows]
    refs_cols_lines: List[List[str]] = [[] for _ in range(n_refs)]
    for r in rows:
        for j in range(n_refs):
            refs_cols_lines[j].append(r["refs"][j])

    # Tokenize for CR + fallback SARI
    if tok_mode == "corenlp":
        print(f"[INFO] Tokenizer=corenlp for CR/fallback at {args.corenlp_url} (batch={args.corenlp_batch_size})")
        orig_tokens = corenlp_tokenize_lines(
            orig_lines,
            corenlp_url=args.corenlp_url,
            batch_size=args.corenlp_batch_size,
            timeout_sec=args.timeout_sec,
            retry=args.retry,
            retry_sleep_sec=args.retry_sleep_sec,
        )
        refs_tokens_cols: List[List[List[str]]] = []
        for j in range(n_refs):
            toks = corenlp_tokenize_lines(
                refs_cols_lines[j],
                corenlp_url=args.corenlp_url,
                batch_size=args.corenlp_batch_size,
                timeout_sec=args.timeout_sec,
                retry=args.retry,
                retry_sleep_sec=args.retry_sleep_sec,
            )
            refs_tokens_cols.append(toks)
    else:
        if tok_mode == "moses":
            tok_fn = tokenize_moses_en
        else:
            tok_fn = tokenize_whitespace

        print(f"[INFO] Tokenizer={tok_mode} for CR/fallback")
        orig_tokens = [tok_fn(x) for x in orig_lines]
        refs_tokens_cols = [[tok_fn(x) for x in refs_cols_lines[j]] for j in range(n_refs)]

    # Optional: write token cache (whitespace tokenized)
    if args.write_tok_cache:
        print("[INFO] Writing tokenized cache (*.tok)")
        write_lines(data_dir / f"{dataset}.{args.split}.orig.tok", [tokens_to_ws(t) for t in orig_tokens])
        for j in range(n_refs):
            write_lines(
                data_dir / f"{dataset}.{args.split}.simp.{j}.tok",
                [tokens_to_ws(t) for t in refs_tokens_cols[j]],
            )

    used_easse = 0
    used_fallback = 0
    total = n_sents * n_refs

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(n_sents):
            s_tok = orig_tokens[i]
            refs_all_tok = [refs_tokens_cols[j][i] for j in range(n_refs)]

            for ref_id in range(n_refs):
                p_tok = refs_all_tok[ref_id]
                loo_refs_tok = [t for j, t in enumerate(refs_all_tok) if j != ref_id]

                # CR always uses the tokenizer chosen for CR/fallback
                cr = compression_ratio_tokens(s_tok, p_tok)

                # SARI: prefer EASSE (clean policy) if requested and available
                sari_val: Optional[float] = None
                if args.prefer_easse:
                    sari_val = sari_sentence_easse_clean(
                        dataset=dataset,
                        source_raw=rows[i]["orig"],
                        pred_raw=rows[i]["refs"][ref_id],
                        refs_raw=[r for j, r in enumerate(rows[i]["refs"]) if j != ref_id],
                        source_tokens=s_tok,
                        pred_tokens=p_tok,
                        refs_tokens=loo_refs_tok,
                    )

                if sari_val is not None:
                    used_easse += 1
                    sari_loo = sari_val
                else:
                    used_fallback += 1
                    sari_loo = sari_sentence_fallback_tokens(
                        source_tokens=s_tok,
                        pred_tokens=p_tok,
                        refs_tokens=loo_refs_tok,
                        max_gram=args.max_gram,
                    )

                rec = {
                    "dataset": dataset,
                    "split": args.split,
                    "sid": i,
                    "ref_id": ref_id,
                    "complex": rows[i]["orig"],
                    "simple": rows[i]["refs"][ref_id],
                    "refs_all": rows[i]["refs"],
                    "score": {"sari_loo": sari_loo, "cr": cr},
                    "meta": {
                        "tokenizer_for_cr_fallback": tok_mode,
                        "prefer_easse": bool(args.prefer_easse),
                        "easse_clean_policy": "asset_raw__mcts_tokens" if args.prefer_easse else None,
                    },
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Wrote {total} candidates.")
    if args.prefer_easse:
        print(f"[INFO] EASSE used for {used_easse}/{total}. Fallback used for {used_fallback}/{total}.")
        if used_easse == 0:
            print('[WARN] EASSE not available or failed in this environment. Test: python -c "from easse.sari import corpus_sari; print(corpus_sari(orig_sents=[\'a\'], sys_sents=[\'a\'], refs_sents=[[\'a\']]))"')
    else:
        print(f"[INFO] Fallback SARI used for {used_fallback}/{total}.")


if __name__ == "__main__":
    sys.exit(main())