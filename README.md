# Kumi

The name **Kumi** comes from **Kumo**, the model this project builds on, and **Kunumi**, the company its developers come from. This repository pretrains [NVIDIA Kumo Tabular Small](https://arxiv.org/abs/2611.23001) from scratch with the classification head of [TabPFN-3](https://arxiv.org/abs/2605.13986) and a different pretraining curriculum.

## What changes from Kumo

- **Prior:** the test classes only need to be a subset of the training classes, not the same set ([`train/kumo/tabular/loader.py`](train/kumo/tabular/loader.py)).
- **Head:** each test row attends to the training rows and averages their one-hot labels ([`kumi/head.py`](kumi/head.py)). It has 6 heads of 128 channels and handles up to 100 classes, without ECOC.
- **Last ICL layer:** also updates the training rows, which the head reads ([`kumi/icl.py`](kumi/icl.py)).
- **Label embeddings:** start orthonormal.
- **Curriculum:** stages 2 and 3 sample larger tables and more classes ([Train](#train)).
- **Task:** classification only.

## Install

```bash
uv sync
```

## Train

[`run.sh`](run.sh) runs one of the three pretraining stages on one node with several GPUs. Each stage starts from the previous stage's checkpoint and resumes from its own if a run is interrupted. The stages keep Kumo Small's hyperparameters except for rows and classes; Kumo's values are in parentheses. Every stage samples 2–100 features uniformly.

| Stage | Steps   | Rows                     | Classes                            |
|-------|---------|--------------------------|------------------------------------|
| 1     | 500,000 | 1,024                    | 2–10, uniform                      |
| 2     | 40,000  | 400–20,000 (400–10,240)  | 2–50, log-uniform (2–10, uniform)  |
| 3     | 12,000  | 200–100,000 (400–60,000) | 2–100, log-uniform (2–10, uniform) |


## Use

```python
from kumi import KumiTabular

model = KumiTabular("kumi-small-stage3.pt", device="cuda")
model.fit(x_train, y_train)
logits = model.predict(x_test)
```

## License

`train/`, `kumi/icl.py` and `kumi/model.py` derive from NVIDIA's `structured-data-models`, under the [Apache License 2.0](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/LICENSE).
