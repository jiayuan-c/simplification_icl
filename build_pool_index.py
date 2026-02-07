import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
import joblib

NUM_REFS_DEFAULT = 10

def read_lines(path: str):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def load_asset_pool(asset_dir: str, num_refs: int):
    orig_path = os.path.join(asset_dir, "asset.valid.pool.orig")
    orig = read_lines(orig_path)

    refs = []
    for i in range(num_refs):
        p = os.path.join(asset_dir, f"asset.valid.pool.simp.{i}")
        refs.append(read_lines(p))

    # sanity
    n = len(orig)
    for i in range(num_refs):
        assert len(refs[i]) == n, f"Ref length mismatch: {i}"

    return orig, refs

def ts_embedding(complex_sent: str, simple_sent: str):
    return f"Complex: {complex_sent} Simplified: {simple_sent}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset_dir", type=str, default="data/asset")
    parser.add_argument("--out_dir", type=str, default="cache/pool_index")
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--num_refs", type=int, default=NUM_REFS_DEFAULT)
    parser.add_argument("--cluster_k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading pool files...")
    pool_orig, pool_refs = load_asset_pool(args.asset_dir, args.num_refs)
    print(f"Pool sentences: {len(pool_orig)} | Refs: {args.num_refs}")

    # Build expanded pool pairs (orig, ref)
    pool_pairs = []
    pool_texts = []
    for i in range(len(pool_orig)):
        for r in range(args.num_refs):
            complex_sent = pool_orig[i]
            simple_sent = pool_refs[r][i]
            pool_pairs.append({"query": complex_sent, "simplification": simple_sent})
            pool_texts.append(ts_embedding(complex_sent, simple_sent))

    # Save pool pairs as jsonl (metadata)
    pairs_path = os.path.join(args.out_dir, "pool_pairs.jsonl")
    with open(pairs_path, "w", encoding="utf-8") as f:
        for item in pool_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved pool pairs: {pairs_path}")

    # Encode
    print("Loading embedding model:", args.embedding_model)
    model = SentenceTransformer(args.embedding_model)

    print("Encoding pool embeddings...")
    embeddings = model.encode(
        pool_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    ).astype(np.float32)

    emb_path = os.path.join(args.out_dir, "pool_embeddings.npy")
    np.save(emb_path, embeddings)
    print(f"Saved embeddings: {emb_path}  shape={embeddings.shape}")

    # Clustering
    print(f"Clustering with KMeans k={args.cluster_k} ...")
    kmeans = KMeans(n_clusters=args.cluster_k, random_state=args.seed, n_init=10)
    cluster_ids = kmeans.fit_predict(embeddings)

    # Normalize centers for cosine-like dot product
    centers = kmeans.cluster_centers_.astype(np.float32)
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)
    centers_path = os.path.join(args.out_dir, "cluster_centers.npy")
    np.save(centers_path, centers)

    # Build mapping cluster -> indices
    cluster_to_indices = {}
    for idx, cid in enumerate(cluster_ids.tolist()):
        cluster_to_indices.setdefault(str(cid), []).append(idx)

    mapping_path = os.path.join(args.out_dir, "cluster_to_indices.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(cluster_to_indices, f, ensure_ascii=False)

    # Save kmeans model (optional, but useful for inspection)
    kmeans_path = os.path.join(args.out_dir, "kmeans.joblib")
    joblib.dump(kmeans, kmeans_path)

    # Save config
    config = {
        "asset_dir": args.asset_dir,
        "embedding_model": args.embedding_model,
        "num_refs": args.num_refs,
        "cluster_k": args.cluster_k,
        "seed": args.seed,
        "embeddings_file": os.path.basename(emb_path),
        "pairs_file": os.path.basename(pairs_path),
        "centers_file": os.path.basename(centers_path),
        "mapping_file": os.path.basename(mapping_path),
        "kmeans_file": os.path.basename(kmeans_path),
    }
    config_path = os.path.join(args.out_dir, "index_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("✔ Done.")
    print("Index directory:", args.out_dir)
    print("Files:", ", ".join(sorted(os.listdir(args.out_dir))))

if __name__ == "__main__":
    main()
