import os
import random
import argparse

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

def split_asset_valid(
    asset_dir,
    ratio=0.8,
    num_refs=10,
    seed=42
):
    random.seed(seed)

    # -------- paths --------
    orig_path = os.path.join(asset_dir, "asset.valid.orig")
    simp_paths = [
        os.path.join(asset_dir, f"asset.valid.simp.{i}")
        for i in range(num_refs)
    ]

    # -------- read data --------
    orig_lines = read_lines(orig_path)
    simp_lines = [read_lines(p) for p in simp_paths]

    num_samples = len(orig_lines)
    for i, lines in enumerate(simp_lines):
        assert len(lines) == num_samples, \
            f"Length mismatch in asset.valid.simp.{i}"

    # -------- create indices --------
    indices = list(range(num_samples))
    random.shuffle(indices)

    split_idx = int(num_samples * ratio)
    pool_indices = sorted(indices[:split_idx])
    dev_indices  = sorted(indices[split_idx:])

    print(f"Total samples : {num_samples}")
    print(f"Pool samples  : {len(pool_indices)}")
    print(f"Dev samples   : {len(dev_indices)}")

    # -------- split & write --------
    def write_split(name, selected_indices):
        write_lines(
            os.path.join(asset_dir, f"asset.valid.{name}.orig"),
            [orig_lines[i] for i in selected_indices]
        )

        for r in range(num_refs):
            write_lines(
                os.path.join(asset_dir, f"asset.valid.{name}.simp.{r}"),
                [simp_lines[r][i] for i in selected_indices]
            )

    write_split("pool", pool_indices)
    write_split("dev", dev_indices)

    print("✔ Split completed.")
    print("Generated files:")
    print("  asset.valid.pool.orig / simp.*")
    print("  asset.valid.dev.orig  / simp.*")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset_dir", type=str, required=True)
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    split_asset_valid(
        asset_dir=args.asset_dir,
        ratio=args.ratio,
        seed=args.seed
    )
