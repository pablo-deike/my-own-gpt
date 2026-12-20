# own-gpt

A small character-level GPT trained on Shakespeare, built step by step while
following Andrej Karpathy's lecture
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
It is scaled down to train in a few minutes on a laptop CPU, no GPU needed.

## Credits

The model code follows Karpathy's lecture code in
[karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture)
(MIT license), with the CPU-friendly config suggested in
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT). The changes here are
the smaller hyperparameters, the checkpoint saving, and `generate.py`.
`input.txt` is the Tiny Shakespeare dataset from
[karpathy/char-rnn](https://github.com/karpathy/char-rnn); Shakespeare's works
are in the public domain.

## Files

| File | What it is |
|---|---|
| `bigram.py` | Bigram model: each character predicts the next from a lookup table, no attention |
| `v2.py` | Adds one self-attention head and position embeddings |
| `v3.py` | The full model: multi-head attention, feed-forward layers, 4 stacked blocks with residual connections, LayerNorm and dropout. Saves the trained model to `v3.pt` |
| `generate.py` | Loads `v3.pt` and writes new text, without re-training |

## Run it

Needs [uv](https://docs.astral.sh/uv/). It installs the CPU build of PyTorch.

```bash
uv sync
uv run python v3.py                  # train (~7 min on a laptop CPU), writes v3.pt
uv run python generate.py v3.pt      # generate 500 characters from the saved model
uv run python generate.py v3.pt --tokens 1000 --seed 42
```

The same checkpoint and the same `--seed` always give the same text.

On a machine with an NVIDIA GPU, remove the `[[tool.uv.index]]` and
`[tool.uv.sources]` sections from `pyproject.toml` and run `uv sync` to get
the CUDA build.

## Results

Validation loss at the end of training (lower is better):

| Model | Parameters | Val loss |
|---|---|---|
| `bigram.py` (3000 steps) | 4k | 2.49 |
| `v2.py`, one attention head (5000 steps) | 7.5k | 2.40 |
| `v3.py`, full model, small config (5000 steps) | 0.82M | 1.65 |

Sample from `v3.py`:

```
SORfUT:
Canister, tell, bazouns himself, you go; till:
you dissers your and Bosom.

Second CitizaLA:
The innocent time them thereof.

JULIET:
Haps, to being right suse me, this is are teither
self; in this passived oath, therefore.
```

`v3.py` uses `batch_size=16, block_size=64, n_embd=128, n_head=4, n_layer=4`.
The config at the end of the lecture (`batch_size=64, block_size=256,
n_embd=384, n_head=6, n_layer=6`, 10.8M parameters) reaches about 1.48 but
would take around 9 hours on a laptop CPU.
