# SliMOO

> Interpretable multi-objective evolutionary search for LLM depth pruning.

SliMOO drops blocks in Llama-3.1-70B under a fixed sparsity. Language, commonsense, math, and code are separate objectives. TLIP removes each free block once and records the sparse-KL change per task; the search uses that matrix to bias swaps, then keeps a Pareto set with NSGA-II and hypervolume.

The first four and last four blocks stay. Extra blocks can be pinned with `--keep_layers` (comma-separated ids, or a text file). TLIP does not profile those blocks. This repo is the search only.

## Setup

```bash
pip install -r requirements.txt
```

Llama-3.1-70B in bf16 needs a few GPUs. Calibration loads FineWeb-Edu, GSM8K, DeepScaleR, and python-codes-25k at runtime through Hugging Face (or its local cache). These datasets and the model weights are not bundled.

Download [`commonsense_170k.json` from LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/commonsense_170k.json) separately and save it as `data/commonsense_170k.json`, or pass its local path with `--commonsense_path` when invoking `main.py`. SliMOO does not redistribute this JSON or download it automatically. Upstream provides an [ODC-By data license](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/DATA_LICENSE) separately from its [Apache-2.0 code license](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/LICENSE). The data license covers database rights; individual contents may have separate terms, which users should review at their sources.

## Run

Set `MODEL` to a local Llama-3.1-70B model directory or a Hugging Face model ID, and adjust `CUDA_VISIBLE_DEVICES` in `run_llama70b.sh` for your machine:

```bash
MODEL=/path/to/Llama-3.1-70B bash run_llama70b.sh
```

That is the 25% whole-layer setting in the paper. Calibration is 65536 tokens per domain at length 8192. TLIP uses 8192 tokens per task. Search is 30 generations, population 4, 64 offspring, 128 initial masks, crossover rate 0.3, and the same 2048 / 4096 / 16384 token schedule with 16 / 8 / 4 survivors for initialization and each generation. The first four and last four blocks are kept, and TLIP skips them. Without flash-attention the code uses sdpa.

`drop_configs/llama3-70b-25/layer_drop_config.txt` has one mask per generation; the last line is the one to use. Whole-block lines are dropped block ids. Sub-layer lines are `none`, `attn`, `mlp`, or `attn+mlp` per block. `importance.npz` is the TLIP matrix.

## Support and Contributions

For questions, bug reports, feature requests, and contributions, use this repository's GitHub Issues and pull requests. For security vulnerabilities, follow [SECURITY.md](.github/SECURITY.md). Changes are reviewed by the repository's [code owners](.github/CODEOWNERS).

## License

This project is licensed under the [Apache License 2.0](LICENSE).
