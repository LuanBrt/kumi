# Kumi

The name **Kumi** comes from **Kumo**, the model this project builds on, and **Kunumi**, the company its developers come from.

This repository pretrains [NVIDIA Kumo Tabular](https://arxiv.org/abs/2611.23001) (Small) from scratch with the classification head of [TabPFN-3](https://arxiv.org/abs/2605.13986). Kumo comes from [`structured-data-models`](https://github.com/NVIDIA/structured-data-models), pinned to commit `9eb0395`.

## What changes from Kumo

- **Head:** each test row attends to the training rows and averages their one-hot labels ([`kumi/head.py`](kumi/head.py)). ECOC is removed.
- **Last ICL layer:** also updates the training rows, which the head reads ([`kumi/icl.py`](kumi/icl.py)).
- **Label embeddings:** start orthonormal.

## Install

```bash
uv sync --extra eval
```

## License

`train/`, `kumi/icl.py` and `kumi/model.py` derive from NVIDIA's `structured-data-models`, under the [Apache License 2.0](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/LICENSE). See [`NOTICE`](NOTICE).
