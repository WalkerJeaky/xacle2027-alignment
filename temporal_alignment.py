"""Compare unordered local evidence with explicit first-to-last event order."""
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from alignment_ridge import load_split
from kernel_alignment import OUT as PRIOR, distance, dual_fit, gram, kernel, to_scores
from match_features import with_products
from temporal_audio import OUT


def local_features(audio, text, clause, marked):
    """Inputs are normalized embeddings for four windows and two clause scores per window."""
    mean = audio.mean(axis=1)
    vectors = np.column_stack((mean, audio.std(axis=1), mean * text))
    cosine = np.einsum("bwd,bd->bw", audio, text)
    early, late = np.triu_indices(4, k=1)
    forward = (clause[:, early, 0] + clause[:, late, 1]).max(1) / 2
    backward = (clause[:, late, 0] + clause[:, early, 1]).max(1) / 2
    coverage = clause.max(axis=1).min(axis=1)
    pooled = np.column_stack((cosine.mean(1), cosine.std(1), cosine.min(1), cosine.max(1),
                              coverage, np.maximum(forward, backward), abs(forward - backward), marked))
    # Both directional features change sign when the window order is reversed.
    trend = (clause[:, :, 1] - clause[:, :, 0]) @ np.array([-3, -1, 1, 3], np.float32) / 8
    order = np.column_stack((forward - backward, trend))
    return vectors, pooled, order


def read(split, device):
    frame, global_emb = load_split(split)
    with np.load(OUT / f"{split}.npz") as data:
        np.testing.assert_array_equal(data["names"], frame.wav_file_name)
        audio, clause, marked = (data[k] for k in ("audio", "clause", "marked"))
    text = global_emb[:, 768:]
    local = local_features(audio, text, clause, marked)
    reverse = local_features(audio[:, ::-1], text, clause[:, ::-1], marked)
    for normal, flipped in zip(local[:2], reverse[:2]):
        np.testing.assert_allclose(normal, flipped, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(local[2], -reverse[2], atol=2e-6)
    matrices = (with_products(global_emb), *local)
    return frame, [torch.from_numpy(x).to(device) for x in matrices], marked


def build(training, query, gamma):
    train_k, query_k, standardized = [], [], []
    for i, (x, v) in enumerate(zip(training, query)):
        mu, sd = x.mean(0), x.std(0, unbiased=False)
        sd = torch.where(sd > 0, sd, 1.)
        z, q = (x - mu) / sd, (v - mu) / sd
        k, vk = gram(z, z), gram(q, z)
        if i == 0:
            k = kernel(k, distance(z, z, k), gamma)
            vk = kernel(vk, distance(q, z, vk), gamma)
        train_k.append(k)
        query_k.append(vk)
        standardized.append((mu, sd, z))
    # Keep both local blocks on comparable scales despite their different dimensions.
    return ([train_k[0], (train_k[1] + train_k[2]) * .5, train_k[3]],
            [query_k[0], (query_k[1] + query_k[2]) * .5, query_k[3]], standardized)


def score(ks, vks, truth, reg, bag, order):
    k = torch.add(ks[0], ks[1], alpha=bag)
    k.add_(ks[2], alpha=order)
    dual, bias = dual_fit(k, truth, reg)
    vk = torch.add(vks[0], vks[1], alpha=bag)
    vk.add_(vks[2], alpha=order)
    return to_scores(vk @ dual + bias), dual, bias


def deployment_head(standardized, gamma, dual, bias, bag, order):
    mu, sd, basis = standardized[0]
    head = dict(mu=mu.cpu(), sd=sd.cpu(), basis=basis.cpu(), dual=dual.cpu(), gamma=float(gamma))
    coefficients = []
    for (mean, scale, z), weight in zip(standardized[1:], (bag / 2, bag / 2, order)):
        coef = weight * (z.T @ dual) / (z.shape[1] * scale)
        bias = bias - mean @ coef
        coefficients.append(coef.cpu())
    head.update(offset=bias.cpu(), local_coef=coefficients)
    return head


def infer(head, global_features, local, direction_only=False):
    z = (global_features - head["mu"]) / head["sd"]
    basis = head["basis"]
    dot = gram(z, basis)
    raw = kernel(dot, distance(z, basis, dot), head["gamma"]) @ head["dual"] + head["offset"]
    coefficients = head["local_coef"][-1:] if direction_only else head["local_coef"]
    for features, coef in zip(local, coefficients):
        raw += features @ coef
    return to_scores(raw)


@torch.inference_mode()
def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, x, _ = read("train", device)
    valid, v, marked = read("validation", device)
    frame = valid[["wav_file_name", "average_score", "text", "model_name"]].copy()
    frame["has_order"] = marked
    reference = pd.read_csv(PRIOR / "validation_predictions.csv").set_index("wav_file_name").loc[frame.wav_file_name]
    frame["whole"] = reference.kernel.to_numpy()
    frame["whole_heldout"] = reference.kernel_heldout.to_numpy()
    previous = pd.read_csv(PRIOR / "selected.csv").query("system == 'kernel'").set_index("fold")
    y = torch.tensor(train.average_score.to_numpy(), dtype=torch.float32, device=device)
    bucket = train.text.map(lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % 5 == 0).to_numpy()
    sources = sorted(set(train.model_name) - {"audiocaps"})
    chosen = []
    for fold in ["all", *sources]:
        keep = train.model_name.to_numpy() != fold
        inner, tune = keep & ~bucket, keep & bucket
        train_y = train.average_score.to_numpy()[tune]
        ids = train.model_name.to_numpy()[tune]
        gamma, reg = previous.loc[fold, ["gamma", "regularization"]]
        ks, qs, stats = build([a[inner] for a in x], [a[tune] for a in x], gamma)
        del stats

        def quality(b, o):
            p, _, _ = score(ks, qs, y[inner], reg, b, o)
            macro = [spearmanr(train_y[ids == s], p[ids == s]).statistic for s in sources if s != fold]
            return (spearmanr(train_y, p).statistic + np.mean(macro)) / 2

        bag = max((.05, .25, 1., 4.), key=lambda b: quality(b, 0.))
        order = max((.001, .01, .1, 1.), key=lambda o: quality(bag, o))
        direction = max((.001, .01, .1, 1.), key=lambda o: quality(0., o))
        del ks, qs
        take = np.ones(len(valid), bool) if fold == "all" else valid.model_name.to_numpy() == fold
        ks, qs, stats = build([a[keep] for a in x], [a[take] for a in v], gamma)
        for name, coverage, strength in (("bag", bag, 0.), ("ordered", bag, order), ("direction", 0., direction)):
            p, dual, bias = score(ks, qs, y[keep], reg, coverage, strength)
            frame.loc[take, name if fold == "all" else name + "_heldout"] = p
            if strength:
                # Reverse the four windows, holding the full-clip embedding fixed.
                # Only the two signed features change, before fold standardization.
                _, sd, z = stats[3]
                coef = (strength / z.shape[1]) * (z.T @ dual) / sd
                raw = (qs[0] + coverage * qs[1] + strength * qs[2]) @ dual + bias
                reversed_scores = to_scores(raw - 2 * (v[3][take] @ coef))
                reverse_name = "reversed" if name == "ordered" else "direction_reversed"
                frame.loc[take, reverse_name if fold == "all" else reverse_name + "_heldout"] = reversed_scores
            if fold == "all":
                head = deployment_head(stats, gamma, dual, bias, coverage, strength)
                torch.save(head, OUT / f"{name}.pt")
        chosen.append(dict(fold=fold, gamma=gamma, reg=reg, bag=bag, order=order, direction=direction))
        del ks, qs, stats
        print("Finished", fold, flush=True)
    frame.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(chosen).to_csv(OUT / "selected.csv", index=False)
    names = ["whole", "bag", "ordered", "direction"]
    rows = [dict(source=s, **{n:spearmanr(g.average_score, g[n+"_heldout"]).statistic for n in names})
            for s,g in frame.groupby("model_name") if s in sources]
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "heldout.csv", index=False)
    summary = pd.DataFrame([dict(system=n, SRCC=spearmanr(frame.average_score, frame[n]).statistic,
                                 MSE=np.mean((frame[n]-frame.average_score)**2), macro=folds[n].mean(),
                                 order_subset=spearmanr(frame.average_score[marked], frame[n][marked]).statistic,
                                 n_order=int(marked.sum())) for n in names])
    summary.to_csv(OUT / "metrics.csv", index=False)
    print(summary.to_string(index=False), folds.to_string(index=False), sep="\n")


if __name__ == "__main__":
    run()
