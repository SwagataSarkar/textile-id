"""SigLIP embeddings + logistic regression: the baseline every later model has to beat.

Each photo is embedded once (cached in an .npz). A saree's feature vector is the concatenation of
its four per-view embeddings (L2-normalised; a missing view is zeros), so the classifier can learn
that the weave close-up matters more than the drape for some pairs (Patola vs. Pochampally).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .data import Saree
from .images import load_rgb
from .schema import STYLES, VIEWS


class Embedder(Protocol):
    name: str
    dim: int

    def __call__(self, paths: list[Path]) -> np.ndarray: ...


class SiglipEmbedder:
    def __init__(self, repo: str, device: str | None = None, batch_size: int = 16):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else
                                 "cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(repo).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(repo)
        self.name, self.batch_size = repo, batch_size
        self.dim = self.model.config.vision_config.hidden_size

    def __call__(self, paths):
        out = []
        for i in range(0, len(paths), self.batch_size):
            ims = [load_rgb(p) for p in paths[i:i + self.batch_size]]
            inputs = self.processor(images=ims, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                feats = self.model.get_image_features(**inputs)
            # transformers 5 returns a model output; older versions return the pooled tensor
            feats = getattr(feats, "pooler_output", feats)
            out.append(feats.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)


class ColorHistogramEmbedder:
    """Cheap stand-in for tests and the dummy dataset: an RGB histogram. Not a real baseline."""
    name, dim = "color-histogram", 3 * 16

    def __call__(self, paths):
        feats = []
        for p in paths:
            a = np.asarray(load_rgb(p, 128))
            h = [np.histogram(a[..., c], bins=16, range=(0, 256))[0] for c in range(3)]
            feats.append(np.concatenate(h).astype(np.float32))
        return np.stack(feats) if feats else np.zeros((0, self.dim), np.float32)


def embed_with_cache(paths: list[Path], embedder: Embedder, cache_file: Path) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        if str(z["model"]) == embedder.name:
            cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    todo = [p for p in paths if str(p) not in cache]
    if todo:
        vecs = embedder(todo)
        cache.update({str(p): v for p, v in zip(todo, vecs)})
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(cache)
        np.savez(cache_file, model=embedder.name, keys=np.array(keys), vecs=np.stack([cache[k] for k in keys]))
    return {str(p): cache[str(p)] for p in paths}


def saree_features(sarees: list[Saree], vecs: dict[str, np.ndarray], dim: int) -> np.ndarray:
    X = np.zeros((len(sarees), len(VIEWS) * dim), np.float32)
    for i, s in enumerate(sarees):
        for j, view in enumerate(VIEWS):
            p = s.photos.get(view)
            if p is not None:
                v = vecs[str(p)]
                X[i, j * dim:(j + 1) * dim] = v / (np.linalg.norm(v) + 1e-8)
    return X


def fit_and_evaluate(X_train, y_train, X_eval, y_eval, out_dir: Path, alpha_grid=(10.0, 1.0, 0.1),
                     X_val=None, y_val=None, eval_name="test",
                     model_name: str = "SigLIP") -> dict:
    """Fit logistic regression (L2 strength alpha = 1/C, picked on val if given); write metrics + confusion matrix."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make(alpha):
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=5000, class_weight="balanced"))

    best = alpha_grid[len(alpha_grid) // 2]
    val_scores = {}
    if X_val is not None and len(X_val):
        for alpha in alpha_grid:
            val_scores[alpha] = balanced_accuracy_score(y_val, make(alpha).fit(X_train, y_train).predict(X_val))
        best = max(val_scores, key=val_scores.get)
        # refit on train+val with the chosen alpha
        X_train, y_train = np.concatenate([X_train, X_val]), np.concatenate([y_train, y_val])
    clf = make(best).fit(X_train, y_train)
    pred = clf.predict(X_eval)

    labels = [s for s in STYLES if s in set(y_train) | set(y_eval)]
    cm = confusion_matrix(y_eval, pred, labels=labels)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "eval_split": eval_name,
        "n_train": int(len(y_train)), "n_eval": int(len(y_eval)),
        "alpha": best, "val_balanced_accuracy": {str(k): v for k, v in val_scores.items()},
        "accuracy": float(accuracy_score(y_eval, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
        "labels": labels, "confusion_matrix": cm.tolist(),
        "report": classification_report(y_eval, pred, labels=labels, output_dict=True, zero_division=0),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "confusion_matrix.csv", "w") as f:
        f.write("true \\ predicted," + ",".join(labels) + "\n")
        for lab, row in zip(labels, cm):
            f.write(lab + "," + ",".join(map(str, row)) + "\n")
    plot_confusion(cm, labels, out_dir / "confusion_matrix.png",
                   title=f"{model_name.split('/')[-1]} + LogReg, {eval_name} (bal. acc {metrics['balanced_accuracy']:.2f})")
    import joblib
    joblib.dump({"model": clf, "labels": labels}, out_dir / "classifier.joblib")
    return metrics


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = [l.replace("Other handloom / other ikat", "Other / reject") for l in labels]
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(short)), short, rotation=35, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def get_embedder(kind: str, repo: str) -> Embedder:
    factories: dict[str, Callable[[], Embedder]] = {
        "siglip": lambda: SiglipEmbedder(repo),
        "color-histogram": ColorHistogramEmbedder,
    }
    return factories[kind]()
