"""Compare per-coordinate audio-text products with the frozen cosine ridge."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alignment_ridge import OUT as REFERENCE, RESULTS, fit, load_split, predict, with_cosine

OUT = RESULTS / "coordinate_products"


def with_products(features):
    audio, text = np.split(features, 2, axis=1)
    return np.column_stack((with_cosine(features), audio * text))


def run():
    train, train_emb = load_split("train")
    valid, val_emb = load_split("validation")
    saved = pd.read_csv(REFERENCE / "validation_predictions.csv").set_index("wav_file_name")
    frame = valid[["wav_file_name", "text", "model_name", "average_score"]].copy()
    aligned = saved.loc[frame.wav_file_name]
    np.testing.assert_array_equal(aligned.average_score, frame.average_score)
    frame["cosine"] = aligned.concat_cosine.to_numpy()
    frame["cosine_heldout"] = aligned.concat_cosine_heldout.to_numpy()
    features, val_features = with_products(train_emb), with_products(val_emb)
    labels = train.average_score.to_numpy()
    coef, intercept = fit(features, labels)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "products.npz", coef=coef, intercept=intercept)
    with np.load(OUT / "products.npz") as head:
        frame["products"] = predict(val_features, head["coef"], head["intercept"])
    folds = []
    for source in sorted(set(valid.model_name) - {"audiocaps"}):
        keep = train.model_name != source
        take = valid.model_name == source
        coef, intercept = fit(features[keep], labels[keep])
        scores = predict(val_features[take], coef, intercept)
        frame.loc[take, "products_heldout"] = scores
        folds.append(dict(source=source, n=int(take.sum()),
                          cosine=spearmanr(valid.average_score[take], frame.cosine_heldout[take]).statistic,
                          products=spearmanr(valid.average_score[take], scores).statistic))
    fold = pd.DataFrame(folds)
    fold["delta"] = fold.products - fold.cosine
    fold.to_csv(OUT / "heldout.csv", index=False)
    frame.to_csv(OUT / "validation_predictions.csv", index=False)
    metrics = pd.DataFrame([dict(system=s, SRCC=spearmanr(frame.average_score, frame[s]).statistic,
                                 MSE=np.mean((frame.average_score-frame[s])**2), macro=fold[s].mean())
                            for s in ("cosine", "products")])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(metrics.to_string(index=False), fold.to_string(index=False), sep="\n")


if __name__ == "__main__":
    run()
