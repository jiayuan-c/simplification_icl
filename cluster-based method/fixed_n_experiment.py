import os
import json
import time
import random
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from together import Together
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

# read data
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

def load_test_orig(data_dir, prefix):
    data_path = os.path.join(data_dir, f"{prefix}.test.orig")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing test orig: {data_path}")
    return read_lines(data_path)

# cluster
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

def select_n_shot_round_robin(n_shot, ranked_cluster_to_indices, pool_pairs, k):
    selected = []
    r = 0
    while len(selected) < n_shot:
        progressed = False
        for c in range(k):
            cid = str(c)
            lst = ranked_cluster_to_indices.get(cid, [])
            if r < len(lst):
                selected.append(pool_pairs[lst[r]])
                progressed = True
                if len(selected) >= n_shot:
                    break
        if not progressed:
            break
        r += 1
    return selected

def build_prompt(complex, examples):
    prompt = "Simplify the following sentences according to these examples:\n\n"
    for ex in examples:
        prompt += f"Complex: {ex['Complex']}\n"
        prompt += f"Simplified: {ex['simplification']}\n\n"
    prompt += "Now simplify the following sentence, strictly follow the pattern of the examples.\n\n"
    prompt += f"Complex: {complex}\n"
    prompt += "Simplified:"
    return prompt

def clean_output(text):
    text = text.strip()
    tags = ["Simplified:"]
    for tag in tags:
        if tag in text:
            text = text.split(tag, 1)[-1].strip()
    # keep only first line (avoid explanations)
    text = text.splitlines()[0].strip()
    return text

def make_llm(client, args):
    executor = ThreadPoolExecutor(max_workers=4)

    def _llm_call(prompt):
        response = client.chat.completions.create(
            model=args.together_model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that outputs only the simplified sentence."},
                {"role": "user", "content": prompt},
            ],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        return response.choices[0].message.content

    def run_llm_with_retry(prompt, *, max_retries=6, timeout_s=60):
        last_err = None
        for attempt in range(1, max_retries + 1):
            fut = None
            try:
                fut = executor.submit(_llm_call, prompt)
                raw = fut.result(timeout=timeout_s)
                return clean_output(raw)

            except FuturesTimeoutError as e:
                last_err = e
                if fut is not None:
                    try:
                        fut.cancel()
                    except Exception:
                        pass
                msg = f"[timeout {timeout_s}s]"

            except KeyboardInterrupt:
                raise

            except Exception as e:
                last_err = e
                msg = f"[error {type(e).__name__}: {e}]"

            wait = min(60, 2 ** attempt) + random.random()
            print(f"[retry {attempt}/{max_retries}] {msg} sleep {wait:.1f}s", flush=True)
            time.sleep(wait)

        print(f"[give up] last error: {repr(last_err)}", flush=True)
        return "[ERROR]"

    def shutdown():
        try:
            executor.shutdown(wait=False)
        except TypeError:
            executor.shutdown(wait=False)

    return run_llm_with_retry, shutdown

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, required=True)  # asset or mcts
    parser.add_argument("--embed_dir", type=str, required=True)
    parser.add_argument("--k_list", type=str, default="2,4,6,8,10")
    parser.add_argument("--n_shot", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--together_model", type=str, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--timeout_s", type=int, default=60)
    parser.add_argument("--max_retries", type=int, default=6)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # load embeddings
    pool_pairs, embeds = load_pool_pairs_and_embeddings(args.embed_dir)

    # load test original sentences
    orig_sents = load_test_orig(args.data_dir, args.prefix)
    print(f"Test orig sentences: {len(orig_sents)}")

    # load clusters
    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]

    client = Together()

    run_llm_with_retry, shutdown_llm = make_llm(client, args)

    try:
        for k in k_list:
            run_dir = os.path.join(args.out_dir, f"cluster_{k}_{args.n_shot}shot")
            os.makedirs(run_dir, exist_ok=True)

            print(f"\n=== dataset={args.prefix} k={k} n={args.n_shot} ===")

            # cluster + rank
            cluster_labels, centers, ranked_cluster_to_indices = cluster_and_rank(embeds, k=k, seed=args.seed, n_init=10)

            np.save(os.path.join(run_dir, f"cluster_{k}_labels.npy"), cluster_labels.astype(np.int32))
            np.save(os.path.join(run_dir, f"cluster_{k}_centers.npy"), centers.astype(np.float32))
            write_json(os.path.join(run_dir, f"cluster_{k}_ranked_indices.json"), ranked_cluster_to_indices)

            # select examples ONCE
            examples = select_n_shot_round_robin(args.n_shot, ranked_cluster_to_indices, pool_pairs, k=k)

            # generate + stream write
            out_path = os.path.join(run_dir, f"cluster_{k}.pred.txt")

            with open(out_path, "w", encoding="utf-8") as f:
                for sent in tqdm(orig_sents, desc=f"Generate test k={k}"):
                    prompt = build_prompt(sent, examples)
                    pred = run_llm_with_retry(prompt, max_retries=args.max_retries, timeout_s=args.timeout_s)
                    pred = pred.strip() or "[EMPTY]"
                    f.write(pred + "\n")
                    f.flush()

            print(f"✔ Wrote: {out_path}")

    finally:
        shutdown_llm()


if __name__ == "__main__":
    main()
