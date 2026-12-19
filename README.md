# <img src="./img/logo.png" width="32" alt=""> WorldCup Sampling for Multi-bit LLM Watermarking

This repository contains the official implementation of **WorldCup**. [![arXiv: 2602.01752](https://img.shields.io/badge/arXiv-2602.01752-b31b1b.svg)](https://arxiv.org/abs/2602.01752)

WorldCup uses message bits to guide tournament sampling as an LLM generates text. It adjusts watermark strength based on the entropy of the next-token distribution. The decoder recovers each bit by measuring agreement across tournament rounds.

![WorldCup assigns message bits to token positions, samples watermarked tokens, and decodes the message from the generated text.](./img/WorldCup.png)

## Setup

From the repository root, install the dependencies for the C4 example on Linux with CUDA 12.4. The commands use the package versions in [`requirements.txt`](./requirements.txt).

```bash
conda create -n worldcup python=3.12 -y
conda activate worldcup
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c requirements.txt transformers datasets sentence-transformers \
    numpy scikit-learn nltk openai tqdm sentencepiece
```

## Datasets

The repository includes preprocessed examples in [`data/`](./data). Set `dataset_name` in [`run.sh`](./run.sh) to select a preset. The script reads `data/<dataset_name>/<dataset_name>.jsonl`.

| `dataset_name` | Dataset | Task | Task metric | Message length |
| --- | --- | --- | --- | ---: |
| `c4` | C4 | Text completion | Perplexity | 16 bits |
| `opengen` | OpenGen | Text completion | Perplexity | 16 bits |
| `trans` | WMT19 | German-to-English translation | BLEU | 2 bits |
| `sum` | CNN/DailyMail | Summarization | ROUGE-1 | 16 bits |
| `qa` | ELI5 | Long-form question answering | GPT-4o score | 32 bits |
| `math` | GSM8K | Math reasoning | Accuracy | 4 bits |

For the four downstream tasks, use an instruction-tuned model with a chat template. BLEU requires NLTK's `punkt_tab` data, ROUGE-1 requires `rouge-score`, and GPT-4o scoring requires API access.

## Usage

### Embed and extract a watermark

The default C4 experiment generates paired watermarked and unwatermarked completions for 200 prompts, then detects the watermark and decodes the 16-bit messages.

1. In [`run.sh`](./run.sh), set `CUDA_VISIBLE_DEVICES` to your GPU ID and `target_model_path` to your checkpoint (e.g., `/models/Meta-Llama-3-8B`). Keep `mode='train'` and `watermark_algorithm='WorldCup'`.
2. For a first run, set `metrics='z_score'` in the `c4` block. To also evaluate perplexity, keep `metrics='z_score,ppl'` and set `eval_model_path` to your evaluation checkpoint.
3. Launch the experiment from the repository root.

```bash
bash run.sh
```

The script runs in the background and writes logs to `log/train/`. With the default C4 settings, results appear in `output/c4/Llama3-8B-Base/1_keys/16_bits/256_tokens/None/`.

- `WorldCup.jsonl` contains the prompts, embedded messages, and both completions.
- `WorldCup.json` reports AUROC, bit accuracy, and the fraction of messages recovered exactly, followed by per-example predictions.

Use `dataset_size` to set the number of examples and `message_length` to set the number of bits. With `base=2`, the number of key groups (`keys_num`) must divide `message_length`. See [`config/WorldCup.json`](./config/WorldCup.json) for watermark strength, context length, and detector settings.

### Evaluate robustness

After generation finishes, set `mode='test'` in `run.sh`. Keep the same model, dataset, and watermark settings so the script can find the saved completions. Choose the attacks in `attack_watermark()` in [`main.py`](./main.py).

- For word deletion alone, set `attackers = ['Word-D']`.
- For all eight attacks, configure the model paths in [`main.py`](./main.py) and [`utils/attack.py`](./utils/attack.py), set up API access in [`utils/utils.py`](./utils/utils.py), and run `python -m nltk.downloader wordnet punkt_tab`.

Run `bash run.sh` again. Each attack writes its own `WorldCup.json` in a directory named after the attack.

## Acknowledgements

> WorldCup builds on the tournament sampling method introduced in [SynthID Text](https://github.com/google-deepmind/synthid-text). We thank the [MarkLLM](https://github.com/THU-BPM/MarkLLM) team for their open-source watermarking toolkit.
