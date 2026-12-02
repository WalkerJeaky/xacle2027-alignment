"""Nested training selection and generator holdout for unordered event coverage."""
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from event_coverage import OUT, TEMPORAL
from kernel_alignment import dual_fit, gram, kernel, prepare, to_scores
from temporal_alignment import read


def inputs(split, device):
    frame, matrices, _ = read(split, device)
    with np.load(OUT / f"{split}.npz") as data:
        np.testing.assert_array_equal(data["names"], frame.wav_file_name)
        features = torch.from_numpy(data["features"]).to(device)
    return frame, (matrices[0], matrices[3], features)


def fit_fold(training, query, scores, params, select, extra_kernel=None):
    x, direction, events = training
    v, vdirection, vevents = query
    mu, sd, z, k, dist, q, qdist = prepare(x, v)
    k, q = kernel(k, dist, params.gamma), kernel(q, qdist, params.gamma)
    del dist, qdist

    def standardize(a, b):
        mean, scale = a.mean(0), a.std(0, unbiased=False)
        scale = torch.where(scale > 0, scale, 1.)
        return (a - mean) / scale, (b - mean) / scale, mean, scale

    d, vd, dm, ds = standardize(direction, vdirection)
    k.add_(gram(d, d), alpha=params.direction)
    q.add_(gram(vd, d), alpha=params.direction)
    if extra_kernel is not None:
        train_extra, query_extra, extra_weight = extra_kernel
        extra, vextra, xm, xs = standardize(train_extra, query_extra)
        k.add_(gram(extra, extra), alpha=extra_weight)
        q.add_(gram(vextra, extra), alpha=extra_weight)
    predictions, heads, strengths = {}, {}, {}
    for name, columns in (("strong", 3), ("coverage", 5)):
        e, ve, em, es = standardize(events[:, :columns], vevents[:, :columns])
        ek, eq = gram(e, e), gram(ve, e)

        def fit(weight):
            dual, offset = dual_fit(torch.add(k, ek, alpha=weight), scores, params.reg)
            pred = to_scores(torch.add(q, eq, alpha=weight) @ dual + offset)
            return pred, dual, offset

        if callable(select):
            strengths[name] = max((0., .001, .03, 1.), key=lambda w: select(fit(w)[0]))
        else:
            weight = select[name]
            pred, dual, offset = fit(weight)
            dc = params.direction * (d.T @ dual) / (d.shape[1] * ds)
            ec = weight * (e.T @ dual) / (columns * es)
            predictions[name] = pred
            heads[name] = dict(mu=mu, sd=sd, basis=z, gamma=float(params.gamma), dual=dual,
                               offset=offset - dm @ dc - em @ ec, local_coef=[dc, ec])
            if extra_kernel is not None:
                xc = extra_weight * (extra.T @ dual) / (extra.shape[1] * xs)
                heads[name]["local_coef"].append(xc)
                heads[name]["offset"] = heads[name]["offset"] - xm @ xc
    return predictions, heads, strengths


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, x = inputs("train", device)
    valid, v = inputs("validation", device)
    truth = train.average_score.to_numpy()
    y = torch.tensor(truth, device=device, dtype=torch.float32)
    old = pd.read_csv(TEMPORAL / "predictions.csv")
    np.testing.assert_array_equal(old.wav_file_name, valid.wav_file_name)
    frame = old[["wav_file_name", "text", "model_name", "average_score", "has_order", "direction", "direction_heldout"]].copy()
    frame["eligible"] = v[2][:, 0].cpu().numpy().astype(bool)
    held = train.text.map(lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % 5 == 0).to_numpy()
    previous = pd.read_csv(TEMPORAL / "selected.csv").set_index("fold")
    ids = train.model_name.to_numpy()
    sources = sorted(set(ids) - {"audiocaps"})
    chosen = []
    for fold in ["all", *sources]:
        keep = ids != fold
        inner, tune = keep & ~held, keep & held
        def quality(pred):
            labels, source = truth[tune], ids[tune]
            macro = [spearmanr(labels[source == s], pred[source == s]).statistic for s in sources if s != fold]
            return (spearmanr(labels, pred).statistic + np.mean(macro)) / 2

        params = previous.loc[fold]
        _, _, weights = fit_fold([a[inner] for a in x], [a[tune] for a in x], y[inner], params, quality)
        chosen.append(dict(fold=fold, **weights))
        take = np.ones(len(valid), bool) if fold == "all" else valid.model_name.to_numpy() == fold
        preds, heads, _ = fit_fold([a[keep] for a in x], [a[take] for a in v], y[keep], params, weights)
        for name, pred in preds.items():
            frame.loc[take, name if fold == "all" else name + "_heldout"] = pred
            if fold == "all":
                torch.save(heads[name], OUT / f"{name}.pt")
        del heads
        print(fold, weights, flush=True)
    frame.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(chosen).to_csv(OUT / "selected.csv", index=False)


if __name__ == "__main__":
    main()
