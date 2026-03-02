from pathlib import Path

DATA_DIR = Path("data/mcts")

def load_mcts(split: str):
    # MCTS references are simp.0..4 (5 refs)
    orig_path = DATA_DIR / f"mcts.{split}.orig"
    refs_paths = [DATA_DIR / f"mcts.{split}.simp.{i}" for i in range(5)]

    origs = orig_path.read_text(encoding="utf-8").splitlines()
    refs = [p.read_text(encoding="utf-8").splitlines() for p in refs_paths]

    data = []
    for i in range(len(origs)):
        data.append({
            "orig": origs[i],
            "refs": [refs[j][i] for j in range(5)]
        })
    return data
