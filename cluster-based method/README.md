## Clustering-based Selection
### First-stage: Selecting the best n-shot setting

Build demonstration pool embeddings and cluster all embeddings into 8 clusters by running:
```
python build_pool_index.py --path_dir --prefix --num_refs --out_dir
```
Then change the number of demonstrations to find the best n-shot number on development set by running:
```
python find_best_nshot.py --data_dir --prefix --index_dir --out_dir --n_shot --together_model
```
When writing the prompt, a system prompt besides user prompts is necessary, it ensures the model to generate stable, reliable and clean outputs in certain format, without extra explanation information.

To get the selected demonstrations for human evaluation, use `inspect_selected_examples.py`.

### Second-stage: Fixing n and varying k (clusters)

From the first-stage experiment, we already know the best n, fix it in this stage and vary the number of clusters (k = 2, 4, 6, 8, 10). The experiments at this stage are conducted on the test set.
```
python fixed_n_experiment.py --data_dir --prefix --embed_dir --n_shot --out_dir --together_model
```

## Evaluation
We use SARI and BLEU provided in [EASSE](https://github.com/feralvam/easse)  for evaluation.

For English dataset ASSET, directly run:
```
easse evaluate -t custom --orig_sents_path --refs_sents_paths --sys_sents_path --metrics "sari,bleu"
```
For Chinese dataset MCTS, all files including source, references and prediction should first be tokenized. Here we use the tokenizer provided by [CoreNLP](https://stanfordnlp.github.io/CoreNLP/). Code is in `corenlp_tokenizer.py`.