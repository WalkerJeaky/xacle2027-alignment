"""Test one extra feature: cosine similarity of the two frozen CLAP embeddings."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "alignment_ridge"
META = ROOT / "baseline/datasets/XACLE_Challenge_2027_development_dataset/meta_data"


def load_split(split):
    frame = pd.read_csv(META / f"{split}_average.csv")
    with np.load(RESULTS / "m2d_clap_features" / f"{split}.npz") as cache:
        np.testing.assert_array_equal(cache["names"], frame.wav_file_name.to_numpy())
        features = cache["features"]
    assert features.shape == (len(frame), 1536) and np.isfinite(features).all()
    return frame, features


def with_cosine(features):
    audio, text = np.split(features, 2, axis=1)
    cosine = np.einsum("ij,ij->i", audio, text)
    return np.column_stack((features, cosine))


def fit(x, y):
    # Standardize using the training fold only. The regularization parameter
    # is fixed across both systems and all folds, without validation tuning.
    x = x.astype(np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x -= mean
    x /= scale
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += 0.1 * len(y)
    std_coef = solve(gram, x.T @ (y - y.mean()), assume_a="pos")
    coef = std_coef / scale
    return coef, y.mean() - mean @ coef


def predict(x, coef, intercept):
    # The subjective alignment scale runs from 0 to 10.
    values = np.clip(x @ coef + intercept, 0, 10)
    return np.array([round(float(v), 2) for v in values])


def main():
    train, x = load_split("train")
    valid, v = load_split("validation")
    y = train.average_score.to_numpy()
    incumbent = pd.read_csv(RESULTS / "control/validation_predictions.csv").set_index("wav_file_name")
    predicted = valid[["wav_file_name", "text", "average_score", "model_name"]].copy()
    predicted["incumbent"] = incumbent.loc[valid.wav_file_name, "pred_score"].to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    folds = []
    for name in ("concat", "concat_cosine"):
        features, val_features = (x, v) if name == "concat" else (with_cosine(x), with_cosine(v))
        coef, intercept = fit(features, y)
        np.savez(OUT / f"{name}.npz", coef=coef, intercept=intercept)
        with np.load(OUT / f"{name}.npz") as saved:
            predicted[name] = predict(val_features, saved["coef"], saved["intercept"])
        for source in sorted(set(valid.model_name) - {"audiocaps"}):
            keep = (train.model_name != source).to_numpy()
            test = (valid.model_name == source).to_numpy()
            coef, intercept = fit(features[keep], y[keep])
            scores = predict(val_features[test], coef, intercept)
            predicted.loc[test, name + "_heldout"] = scores
            folds.append(dict(system=name, source=source, train_n=int(keep.sum()), val_n=int(test.sum()),
                              SRCC=spearmanr(valid.average_score[test], scores).statistic))
    predicted.to_csv(OUT / "validation_predictions.csv", index=False)
    folded = pd.DataFrame(folds)
    folded.to_csv(OUT / "heldout_sources.csv", index=False)
    print(folded.pivot(index="source", columns="system", values="SRCC"))
    summary = []
    for name in ("incumbent", "concat", "concat_cosine"):
        scores = predicted[name]
        summary.append(dict(system=name, validation_SRCC=spearmanr(valid.average_score, scores).statistic,
                            validation_MSE=np.mean((scores - valid.average_score) ** 2),
                            heldout_macro_SRCC=folded.loc[folded.system == name, "SRCC"].mean()))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "metrics.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
