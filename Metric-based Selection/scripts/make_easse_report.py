import argparse
from pathlib import Path


def read_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--refs", required=True, help="Comma-separated ref file paths")
    ap.add_argument("--sys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default="sari,bleu")
    ap.add_argument("--lowercase", action="store_true")
    ap.add_argument("--tokenizer", default="13a")  # EASSE default tokenizer name
    return ap.parse_args()


def main():
    args = parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    refs_paths = [p.strip() for p in args.refs.split(",") if p.strip()]
    metrics = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]

    print(f"[make_easse_report] writing to: {out_path.resolve()}")
    print(f"[make_easse_report] metrics: {metrics}")
    print(f"[make_easse_report] refs: {len(refs_paths)} files")

    # ---- load data as lists ----
    orig_sents = read_lines(args.orig)
    sys_sents = read_lines(args.sys)
    refs_sents = [read_lines(p) for p in refs_paths]  # list of ref-files, each is a list of lines

    # basic sanity checks (prevents silent weirdness)
    n = len(orig_sents)
    if len(sys_sents) != n:
        raise ValueError(f"Line count mismatch: orig={n}, sys={len(sys_sents)} ({args.sys})")
    for i, ref in enumerate(refs_sents):
        if len(ref) != n:
            raise ValueError(f"Line count mismatch: orig={n}, ref{i}={len(ref)} ({refs_paths[i]})")

    from easse.report import write_html_report

    write_html_report(
        str(out_path),
        orig_sents,
        sys_sents,
        refs_sents,
        test_set="custom",
        lowercase=args.lowercase,
        tokenizer=args.tokenizer,
        metrics=metrics,
    )

    if not out_path.exists():
        raise RuntimeError("Report generation finished but output HTML was not created.")
    print(f"[make_easse_report] DONE. size={out_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()