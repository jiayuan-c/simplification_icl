import os
import json
import random
import argparse
import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
import joblib

NUM_REFS_ASSET = 10
NUM_REFS_MCTS = 5

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def load_pool(path_dir, num_refs, prefix):
    orig_path = os.path.join(path_dir, f"{prefix}.train.orig")
    orig_sents = read_lines(orig_path)

    refs = []
    for i in range(num_refs):
        p = os.path.join(path_dir, f"{prefix}.train.simp.{i}")
        refs.append(read_lines(p)) # nested list

    # sanity
    n = len(orig_sents)
    for i in range(num_refs):
        assert len(refs[i]) == n, f"Ref length mismatch: {i}"

    return orig_sents, refs

def ts_embedding(complex_sent, simple_sent):
    return F"{complex_sent} [SEP] {simple_sent}"
    # 加SEP的好处：模型更容易知道前半段是输入、后半段是输出，减少把两句当成连续自然语言的歧义。

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--num_refs", type=int, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--cluster_k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading pool files...")
    pool_orig, pool_refs = load_pool(args.path_dir, args.num_refs, args.prefix)
    print(f"Pool sentences: {len(pool_orig)} | Refs: {args.num_refs}")

    # Build expanded pool pairs (orig, ref)
    pool_pairs = [] # 储存元数据，用于后续给llm喂prompt
    pool_texts = [] # 用于embedding的数据格式
    for i in range(len(pool_orig)):
        for r in range(args.num_refs):
            complex_sent = pool_orig[i]
            simple_sent = pool_refs[r][i]
            pool_pairs.append({"Complex": complex_sent, "simplification": simple_sent})
            pool_texts.append(ts_embedding(complex_sent, simple_sent))

    # Save pool pairs as jsonl (metadata)保存所有的长难句对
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
        normalize_embeddings=True # L2
    ).astype(np.float32)

    emb_path = os.path.join(args.out_dir, "pool_embeddings.npy")
    np.save(emb_path, embeddings)
    print(f"Saved embeddings: {emb_path}  shape={embeddings.shape}")

    # Clustering
    # fit训练每个cluster的中心，predict给每个样本分配cluster label
    print(f"Clustering with KMeans k={args.cluster_k} ...")
    kmeans = KMeans(n_clusters=args.cluster_k, random_state=args.seed, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    # Normalize centers for cosine-like dot product
    # 取出每个cluster的中心向量，并做L2归一化后保存
    centers = kmeans.cluster_centers_.astype(np.float32)
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)
    centers_path = os.path.join(args.out_dir, "cluster_centers.npy")
    np.save(centers_path, centers)

    # Build mapping cluster -> indices
    cluster_to_indices = {}
    for idx, label in enumerate(cluster_labels.tolist()):
        cluster_to_indices.setdefault(str(label), []).append(idx) # JSON 的 key 必须是字符串

    ranked_cluster_to_indices = {}
    for c in range(args.cluster_k):
        key = str(c)
        indices = cluster_to_indices.get(key, [])
        idx_array = np.array(indices, dtype=np.int64)  # 把某个 cluster 里的样本索引列表变成 NumPy 索引数组
        emb_c = embeddings[idx_array]
        center_c = centers[c]

        scores = emb_c @ center_c
        # Stable sort: primary = score desc, secondary = idx asc
        order = np.lexsort((idx_array, -scores))  # lexsort sorts by last key first
        ranked_indices = idx_array[order].tolist()

        ranked_cluster_to_indices[key] = ranked_indices

    ranked_path = os.path.join(args.out_dir, "cluster_ranked_indices.json")
    with open(ranked_path, "w", encoding="utf-8") as f:
        json.dump(ranked_cluster_to_indices, f, ensure_ascii=False)
    print(f"Saved ranked cluster indices: {ranked_path}")

    # Save kmeans model (optional, but useful for inspection)
    kmeans_path = os.path.join(args.out_dir, "kmeans.joblib")
    joblib.dump(kmeans, kmeans_path)

    # Save config
    config = {
        "path_dir": args.path_dir,
        "embedding_model": args.embedding_model,
        "num_refs": args.num_refs,
        "cluster_k": args.cluster_k,
        "seed": args.seed,
        "embeddings_file": os.path.basename(emb_path),
        "pairs_file": os.path.basename(pairs_path),
        "centers_file": os.path.basename(centers_path),
        "ranked_mapping_file": os.path.basename(ranked_path),
        "kmeans_file": os.path.basename(kmeans_path),
    }
    config_path = os.path.join(args.out_dir, "index_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)



if __name__ == "__main__":
    main()

# python build_pool_index.py --path_dir data/asset --prefix asset --num_refs 10 --out_dir cache/asset_experiments
# python build_pool_index.py --path_dir data/mcts --prefix mcts --num_refs 5 --out_dir cache/mcts_experiments