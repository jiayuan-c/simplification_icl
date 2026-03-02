import os
import requests
import sys
import time
from typing import List, Dict, Any
import json


# HTTP API Interaction instead of command
def _corenlp_request(corenlp_url: str, text: str, timeout_sec: int = 300) -> Dict[str, Any]:
    props = {
        "annotators": "tokenize,ssplit",
        "outputFormat": "json",
        "ssplit.eolonly": "true",  # every line as one sentence
        "pipelineLanguage": "zh",
        "tokenize.language": "zh",
    }

    try:
        response = requests.post(
            corenlp_url,
            params={"properties": json.dumps(props, ensure_ascii=False)},
            data=text.encode("utf-8"),
            headers={"Content-Type": "text/plain; charset=utf-8"},
            timeout=timeout_sec
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error while calling CoreNLP server: {e}")
        return {}


def segment_with_corenlp(input_file: str, output_file: str, corenlp_url: str):
    with open(input_file, "r", encoding="utf-8") as infile:
        text = infile.read()

    data = _corenlp_request(corenlp_url, text)

    if not data:
        print(f"Failed to tokenize file: {input_file}")
        return

    with open(output_file, "w", encoding="utf-8") as outfile:
        for sentence in data.get("sentences", []):
            tokens = [token["word"] for token in sentence.get("tokens", [])]
            outfile.write(" ".join(tokens) + "\n")


def process_files(input_files: List[str], corenlp_url: str):
    for input_file in input_files:
        output_file = input_file + ".tok"
        segment_with_corenlp(input_file, output_file, corenlp_url)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python corenlp_tokenizer.py <input_file1> <input_file2> ...")
        sys.exit(1)

    input_files = sys.argv[1:]

    for input_file in input_files:
        if not os.path.exists(input_file):
            print(f"Error: {input_file} does not exist.")
            sys.exit(1)

    corenlp_url = "http://localhost:9000"

    process_files(input_files, corenlp_url)

    print("Tokenization completed for all files.")