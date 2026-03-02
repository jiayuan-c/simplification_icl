import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
from together import Together


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def load_dev_orig(data_dir, prefix):
    orig_path = os.path.join(data_dir, f"{prefix}.dev.orig")
    orig_sents = read_lines(orig_path)
    return orig_sents

def load_embeddings(index_dir):
    config_path = os.path.join(index_dir, "index_config.json")
    with open(config_path, encoding="utf-8") as f:
        config_file = json.load(f)

    with open(os.path.join(index_dir, config_file["ranked_mapping_file"]), encoding="utf-8") as f:
        ranked_cluster_to_indices = json.load(f)  # keys are strings

    # load pairs
    pairs = []
    with open(os.path.join(index_dir, config_file["pairs_file"]), encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))

    return config_file, ranked_cluster_to_indices, pairs

def select_n_shot(n, ranked_cluster_to_indices, pool_pairs, k):
    selected = []
    r = 0  # rank position within each cluster
    while len(selected) < n:
        progressed = False
        for cluster in range(k):
            cid = str(cluster)
            lst = ranked_cluster_to_indices.get(cid, [])
            if r < len(lst):
                selected.append(pool_pairs[lst[r]])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            # All clusters exhausted
            break
        r += 1
    return selected # [{"Complex": "...", "simplification": "..."}, {}, ...]

def build_prompt(complex, examples):
    prompt = "Simplify the following sentences according to these examples:\n\n"
    for example in examples:
        prompt += f"Complex: {example['Complex']}\n"
        prompt += f"Simplified: {example['simplification']}\n\n"
    prompt += "Now simplify the following sentence, strictly follow the pattern of the examples.\n\n"
    prompt += f"Complex: {complex}\n"
    prompt += "Simplified:"
    return prompt

# clean output for easse evaluation
def clean_output(text):
    text = text.strip()
    tags = ["Simplified:"]
    for tag in tags:
        if tag in text:
            text = text.split(tag, 1)[-1].strip()
    # keep only first line (avoid explanations)
    text = text.splitlines()[0].strip()
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--index_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--n_shot", type=int, required=True)
    parser.add_argument("--together_model", type=str, required=True)
    parser.add_argument("--cluster_k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=128) # ?

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # load embeddings
    config_file, ranked_cluster_to_indices, pool_pairs = load_embeddings(args.index_dir)

    # load dev
    orig_sents = load_dev_orig(args.data_dir, args.prefix)
    print(f"Dev orig sentences: {len(orig_sents)}")

    # Together client
    client = Together()

    def run_llm(prompt):
        response = client.chat.completions.create(
            model=args.together_model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that outputs only the simplified sentence."},
                {"role": "user", "content": prompt}
            ],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        return clean_output(response.choices[0].message.content)

    examples = select_n_shot(args.n_shot, ranked_cluster_to_indices, pool_pairs, args.cluster_k)

    out_path = os.path.join(args.out_dir, f"{args.prefix}.{args.n_shot}_shot.txt")
    outputs = []

    for sent in tqdm(orig_sents, desc=f"Generating (n={args.n_shot})"):
        prompt = build_prompt(sent, examples)
        prediction = run_llm(prompt)
        outputs.append(prediction)

    with open(out_path, "w", encoding="utf-8") as f:
        for line in outputs:
            f.write(line + "\n")

if __name__ == "__main__":
    main()

# python find_best_nshot_original.py --data_dir data/asset --prefix asset --index_dir cache/asset_experiments --out_dir n_shot_outputs/llama/asset --n_shot 1 --together_model meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
# python find_best_nshot_original.py --data_dir data/asset --prefix asset --index_dir cache/asset_experiments --out_dir n_shot_outputs/qwen/asset --n_shot 1 --together_model Qwen/Qwen2.5-7B-Instruct-Turbo

# python find_best_nshot_original.py --data_dir data/mcts --prefix mcts --index_dir cache/mcts_experiments --out_dir n_shot_outputs/llama/mcts --n_shot 1 --together_model meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
# python find_best_nshot_original.py --data_dir data/mcts --prefix mcts --index_dir cache/mcts_experiments --out_dir n_shot_outputs/qwen/mcts --n_shot 1 --together_model Qwen/Qwen2.5-7B-Instruct-Turbo