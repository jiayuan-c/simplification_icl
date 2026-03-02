# src/datasets/asset.py
from pathlib import Path

DATA_DIR = Path("data/asset")

def load_asset(split: str):
    orig_path = DATA_DIR / f"asset.{split}.orig"
    origs = orig_path.read_text(encoding="utf-8").splitlines()

    # automatically check how many simp files
    refs_paths = sorted(DATA_DIR.glob(f"asset.{split}.simp.*"))
    refs_all = [
        p.read_text(encoding="utf-8").splitlines()
        for p in refs_paths
    ]

    data = []
    for i, orig in enumerate(origs):
        data.append({
            "sid": i,
            "orig": orig,
            "refs": [refs[j][i] for j, refs in enumerate(refs_all)]
        })
    return data
