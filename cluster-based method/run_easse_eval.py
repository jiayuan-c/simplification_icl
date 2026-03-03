import os
import argparse
import subprocess


def run_easse_evaluate(orig_path, sys_path, ref_paths):
    cmd = [
        "easse", "evaluate",
        "--orig_sents", orig_path,
        "--sys_sents", sys_path,
        "--refs_sents",
    ] + ref_paths

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        print("EASSE evaluation failed:")
        print(result.stderr)
        raise RuntimeError("EASSE evaluate error")

    return result.stdout


def main():
    parser = argparse.ArgumentParser(
        description="Run EASSE evaluation for sentence simplification"
    )

    parser.add_argument(
        "--orig",
        type=str,
        required=True,
        help="Path to original (complex) sentences file"
    )
    parser.add_argument(
        "--sys",
        type=str,
        required=True,
        help="Path to system output file"
    )
    parser.add_argument(
        "--refs_prefix",
        type=str,
        required=True,
        help="Prefix of reference files, e.g. data/asset/asset.valid.dev.simp"
    )
    parser.add_argument(
        "--num_refs",
        type=int,
        default=10,
        help="Number of reference files"
    )

    args = parser.parse_args()

    ref_paths = [
        f"{args.refs_prefix}.{i}"
        for i in range(args.num_refs)
    ]

    print("Running EASSE evaluate...")
    print(f"orig : {args.orig}")
    print(f"sys  : {args.sys}")
    print(f"refs : {ref_paths}")

    output = run_easse_evaluate(
        orig_path=args.orig,
        sys_path=args.sys,
        ref_paths=ref_paths
    )

    print("\n===== EASSE RESULTS =====")
    print(output)


if __name__ == "__main__":
    main()
