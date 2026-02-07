import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from together import Together

NUM_REFS_DEFAULT = 10

def read_lines(path: str):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def load_asset_dev(asset_dir: str, num_refs: int):
    orig_path = os.path.join(asset_dir, "asset.valid.dev.orig")
    orig = read_lines(orig_path)

    refs = []
    for i in range(num_refs):
        p = os.path.join(asset_dir, f"asset.valid.dev.simp.{i}")
        refs.append(read_lines(p))

    n = len(orig)
    for i in range(num_refs):
        assert len(refs[i]) == n, f"Dev ref length mismatch: {i}"
    return orig, refs

def load_index(index_dir: str):
    config_path = os.path.join(index_dir, "index_config.json")
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    centers = np.load(os.path.join(index_dir, cfg["centers_file"])).astype(np.float32)

    with open(os.path.join(index_dir, cfg["mapping_file"]), encoding="utf-8") as f:
        cluster_to_indices = json.load(f)  # keys are strings

    # load pairs
    pairs = []
    with open(os.path.join(index_dir, cfg["pairs_file"]), encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))

    return cfg, centers, cluster_to_indices, pairs

def build_prompt(query: str, examples):
    prompt = "Simplify the following sentences according to these examples:\n\n"
    for ex in examples:
        prompt += f"Complex: {ex['query']}\n"
        prompt += f"Simplified: {ex['simplification']}\n\n"
    prompt += "Now simplify the following sentence.\n\n"
    prompt += f"Complex sentence: {query}\n"
    prompt += "Simple sentence:"
    return prompt

def clean_output(text: str):
    text = text.strip()
    for tag in ["Simple sentence:", "Simplified:"]:
        if tag in text:
            text = text.split(tag, 1)[-1].strip()
    # keep only first line (avoid explanations)
    text = text.splitlines()[0].strip()
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset_dir", type=str, default="data/asset")
    parser.add_argument("--index_dir", type=str, default="cache/pool_index")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--embedding_model", type=str, default=None,
                        help="If None, use the model recorded in index_config.json")
    parser.add_argument("--num_refs", type=int, default=NUM_REFS_DEFAULT)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)

    # Together options
    parser.add_argument("--together_model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=128)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # load index
    cfg, centers, cluster_to_indices, pool_pairs = load_index(args.index_dir)

    emb_model_name = args.embedding_model or cfg["embedding_model"]
    print("Using embedding model:", emb_model_name)
    model = SentenceTransformer(emb_model_name)

    # load dev
    dev_orig, _ = load_asset_dev(args.asset_dir, args.num_refs)
    print(f"Dev sentences: {len(dev_orig)}")

    # Together client
    client = Together()

    def select_by_cluster(query: str, n: int):
        q_emb = model.encode(query, normalize_embeddings=True).astype(np.float32)
        sims = np.dot(centers, q_emb)
        cid = int(np.argmax(sims))

        candidates = cluster_to_indices[str(cid)]
        chosen = random.sample(candidates, k=min(n, len(candidates)))
        return [pool_pairs[i] for i in chosen]

    def run_llm(prompt: str):
        resp = client.chat.completions.create(
            model=args.together_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        return clean_output(resp.choices[0].message.content)

    out_path = os.path.join(args.out_dir, f"sys_dev_n{args.n}.txt")
    outputs = []

    for sent in tqdm(dev_orig, desc=f"Generating (n={args.n})"):
        examples = select_by_cluster(sent, args.n)
        prompt = build_prompt(sent, examples)
        pred = run_llm(prompt)
        outputs.append(pred)

    with open(out_path, "w", encoding="utf-8") as f:
        for line in outputs:
            f.write(line + "\n")

    print("✔ Wrote:", out_path)

if __name__ == "__main__":
    main()
