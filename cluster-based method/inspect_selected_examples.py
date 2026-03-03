import os
import json
import argparse
import numpy as np
from sklearn.cluster import KMeans

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_pool_pairs_and_embeddings(embed_dir):
    pairs_path = os.path.join(embed_dir, "pool_pairs.jsonl")
    emb_path = os.path.join(embed_dir, "pool_embeddings.npy")
    if not os.path.exists(pairs_path):
        raise FileNotFoundError(f"Missing: {pairs_path}")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Missing: {emb_path}")

    pairs = []
    with open(pairs_path, encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))

    embs = np.load(emb_path)
    if embs.dtype != np.float32:
        embs = embs.astype(np.float32)

    if len(pairs) != embs.shape[0]:
        raise ValueError(f"pairs ({len(pairs)}) != embeddings rows ({embs.shape[0]})")

    return pairs, embs

def cluster_and_rank(embeddings, k, seed, n_init=10):
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    cluster_labels = km.fit_predict(embeddings)
    centers = km.cluster_centers_.astype(np.float32)
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12) # L2 normalize
    cluster_to_indices = {}
    for idx, cid in enumerate(cluster_labels.tolist()):
        cluster_to_indices.setdefault(str(cid), []).append(idx) # JSON's keys must be string

    ranked_cluster_to_indices = {}
    for c in range(k):
        key = str(c)
        indices = cluster_to_indices.get(key, [])
        if not indices:
            ranked_cluster_to_indices[key] = []
            continue

        idx_array = np.array(indices, dtype=np.int64)
        emb_c = embeddings[idx_array]
        scores = emb_c @ centers[c]

        # stable tie-break: score desc, idx asc
        order = np.lexsort((idx_array, -scores))
        ranked_cluster_to_indices[key] = idx_array[order].tolist()

    return cluster_labels, centers, ranked_cluster_to_indices

def print_selected_round_robin(n_shot, ranked_cluster_to_indices, pool_pairs, k):
    picked = []  # (cluster_id, rank_in_cluster, global_index)
    r = 0
    while len(picked) < n_shot:
        progressed = False
        for c in range(k):
            cid = str(c)
            lst = ranked_cluster_to_indices.get(cid, [])
            if r < len(lst):
                picked.append((c, r, lst[r]))
                progressed = True
                if len(picked) >= n_shot:
                    break
        if not progressed:
            break
        r += 1

    print(f"=== Selected examples (k={k}, n_shot={n_shot}) ===")
    for i, (c, r, idx) in enumerate(picked, 1):
        ex = pool_pairs[idx]

        # 兼容不同 key 命名（你之前有 Complex/query/complex 等）
        complex_text = ex.get("Complex") or ex.get("query") or ex.get("complex") or ""
        simple_text  = ex.get("simplification") or ex.get("simple") or ""

        print(f"\n[{i}] idx={idx}  cluster={c}  rank={r}")
        print("Complex:", complex_text)
        print("Simple :", simple_text)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed_dir", type=str, required=True, help="dir with pool_pairs.jsonl + pool_embeddings.npy")
    parser.add_argument("--dataset", type=str, required=True, help="asset or mcts (only used for labeling output)")
    parser.add_argument("--n_shot", type=int, required=True, help="asset=4, mcts=6 (your fixed n)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--out_json", type=str, default=None, help="optional path to save selected examples as json")
    args = parser.parse_args()

    pairs, embs = load_pool_pairs_and_embeddings(args.embed_dir)
    cluster_labels, centers, ranked_cluster_to_indices = cluster_and_rank(embs, k=args.k, seed=args.seed, n_init=10)

    print_selected_round_robin(args.n_shot, ranked_cluster_to_indices, pool_pairs=pairs, k=args.k)




if __name__ == "__main__":
    main()