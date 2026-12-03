"""Evaluate Kumi and Kumo Tabular checkpoints on 5 multiclass datasets.

    uv run python evaluate.py CHECKPOINT [CHECKPOINT ...] [--baselines] [--random]

The datasets are wine (3 classes), vehicle (4), glass (6), segment (7) and
digits (10); vehicle, glass and segment are downloaded from OpenML once. Every
method sees the same stratified splits (70% train, 30% test), with the train
part capped at `--max-context` rows. The table reports accuracy and log loss,
averaged over the splits.
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import sdm
import torch
from sklearn.datasets import fetch_openml, load_digits, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sdm.models.kumo.tabular.model import KumoTabular

from kumi import KumiTabular

warnings.filterwarnings("ignore")

OPENML_IDS = {"vehicle": 54, "glass": 41, "segment": 36}
DATASET_NAMES = ("wine", "vehicle", "glass", "segment", "digits")
BASELINES = {
    "kNN (k=5)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "LogisticRegression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
    "RandomForest (500)": lambda: RandomForestClassifier(
        500, n_jobs=-1, random_state=0
    ),
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(random_state=0),
}


def load_dataset(name: str, data_home: str | None) -> pd.DataFrame:
    """Numerical features `f0, f1, ...` and an integer `target` from 0."""
    if name == "wine":
        X, y = load_wine(return_X_y=True, as_frame=True)
    elif name == "digits":
        X, y = load_digits(return_X_y=True, as_frame=True)
    else:
        bunch = fetch_openml(
            data_id=OPENML_IDS[name], as_frame=True, data_home=data_home
        )
        X, y = bunch.data.astype("float64"), bunch.target
    df = X.reset_index(drop=True)
    df.columns = [f"f{i}" for i in range(df.shape[1])]
    df["target"] = LabelEncoder().fit_transform(y.astype(str))
    return df


def make_splits(
    y: np.ndarray, num_splits: int, max_context: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedShuffleSplit(num_splits, test_size=0.3, random_state=0)
    rng = np.random.default_rng(0)
    splits = []
    for train, test in splitter.split(np.zeros(len(y)), y):
        if len(train) > max_context:
            subsample = StratifiedShuffleSplit(
                1, train_size=max_context, random_state=int(rng.integers(2**31))
            )
            keep, _ = next(subsample.split(np.zeros(len(train)), y[train]))
            train = train[keep]
        splits.append((train, test))
    return splits


def score(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    labels = list(range(prob.shape[1]))
    return accuracy_score(y_true, prob.argmax(1)), log_loss(y_true, prob, labels=labels)


def load_kumo(path: str | None, size: str, device: str) -> KumoTabular:
    """Load a `-sdm` checkpoint, or a random Kumo if `path` is None."""
    state = None
    if path is not None:
        state = torch.load(path, map_location=device, weights_only=True)
        if "icl_block.head.query.weight" in state:
            return KumiTabular(path, size=size, device=device)
    model = KumoTabular("classification", size=size, pretrained=False, device=device)
    if state is not None:
        next(iter(model.models.values())).load_state_dict(state)
    return model


def predict_kumo(model, table, train, test, num_classes, args) -> np.ndarray:
    train, test = torch.tensor(train), torch.tensor(test)
    cuda = args.device.startswith("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        out = model(
            x_context=table[train].drop_columns("target"),
            y_context=table[train, "target"],
            x_query=table[test].drop_columns("target"),
            num_estimators=args.estimators,
            generator=torch.Generator(args.device).manual_seed(0),
        )
    # Columns are the classes seen in the context, possibly not all of them.
    prob = np.zeros((len(test), num_classes))
    prob[:, [int(c) for c in out.columns["numerical"]]] = out.numerical.float().cpu()
    return prob


def predict_sklearn(make, X, y, train, test, num_classes) -> np.ndarray:
    clf = make().fit(X[train], y[train])
    prob = np.zeros((len(test), num_classes))
    prob[:, clf.classes_] = clf.predict_proba(X[test])
    return prob


def evaluate(predict, datasets, splits) -> dict[str, tuple[float, float]]:
    results = {}
    for name, df in datasets.items():
        y = df["target"].to_numpy()
        scores = [
            score(y[test], predict(name, train, test)) for train, test in splits[name]
        ]
        results[name] = tuple(np.mean(scores, axis=0))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoints", nargs="*", help="`-sdm` checkpoints")
    parser.add_argument("--size", default="small", help="Model size of the checkpoints")
    parser.add_argument("--baselines", action="store_true", help="Also run scikit-learn baselines")
    parser.add_argument("--random", action="store_true", help="Also run an untrained Kumo")
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES, choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--max-context", type=int, default=1000)
    parser.add_argument("--estimators", type=int, default=4)
    parser.add_argument("--data-home", default=None, help="OpenML cache directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    datasets = {name: load_dataset(name, args.data_home) for name in args.datasets}
    splits = {
        name: make_splits(df["target"].to_numpy(), args.splits, args.max_context)
        for name, df in datasets.items()
    }
    for name, df in datasets.items():
        print(f"{name}: {len(df)} rows, {df.shape[1] - 1} features, "
              f"{df['target'].nunique()} classes")

    rows = []

    def run(label: str, predict) -> None:
        start = time.time()
        results = evaluate(predict, datasets, splits)
        rows.append((label, results))
        acc, loss = np.mean(list(results.values()), axis=0)
        print(f"{label}: acc {acc:.3f}, log loss {loss:.3f} ({time.time() - start:.0f}s)",
              flush=True)

    if args.baselines:
        arrays = {
            name: (df.drop(columns="target").to_numpy(), df["target"].to_numpy())
            for name, df in datasets.items()
        }
        for label, make in BASELINES.items():
            run(label, lambda name, train, test, make=make: predict_sklearn(
                make, *arrays[name], train, test, datasets[name]["target"].nunique()))

    tables = {
        name: sdm.TableTensor.from_pandas(
            df=df,
            stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
            device=args.device,
        )
        for name, df in datasets.items()
    }
    models = [(path.rsplit("/", 1)[-1], path) for path in args.checkpoints]
    if args.random:
        models.insert(0, ("Kumo (random init)", None))
    for label, path in models:
        torch.manual_seed(0)
        model = load_kumo(path, args.size, args.device)
        run(label, lambda name, train, test, model=model: predict_kumo(
            model, tables[name], train, test, datasets[name]["target"].nunique(), args))
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Summary: accuracy / log loss per dataset and their mean.
    width = max(len(label) for label, _ in rows) if rows else 0
    print("\n" + " " * width + "".join(f"  {n:>13}" for n in datasets) + "           mean")
    for label, results in rows:
        cells = "".join(f"  {a:.3f} / {l:.3f}" for a, l in results.values())
        acc, loss = np.mean(list(results.values()), axis=0)
        print(f"{label:<{width}}{cells}  {acc:.3f} / {loss:.3f}")


if __name__ == "__main__":
    main()
