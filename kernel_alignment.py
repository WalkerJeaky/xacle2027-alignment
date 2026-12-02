"""One kernel-ridge head on the existing audio/text/product features."""
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from alignment_ridge import RESULTS, load_split
from match_features import with_products

OUT = RESULTS / "kernel_alignment"
PRIOR = RESULTS / "regularized_alignment"


def gram(left, right):
    return (left @ right.T) / left.shape[1]


def pair_gram(left, right):
    # Implicit inner product of all 768 x 768 audio/text coordinate pairs.
    da = gram(left[:, :768], right[:, :768])
    dt = gram(left[:, 768:1536], right[:, 768:1536])
    return da * dt

def distance(left, right, dot):
    return (left.square().mean(1)[:, None] + right.square().mean(1)[None, :] - 2 * dot).clamp_min_(0)


def kernel(dot, dist, gamma):
    # One positive-definite kernel and one set of fitted coefficients.
    return dot if gamma == 0 else dot + torch.exp(-gamma * dist)


def caption_groups(captions, device):
    rows, cols, weights = [], [], []
    for ids in pd.Series(captions).groupby(list(captions), sort=False).indices.values():
        rows.extend(np.repeat(ids, len(ids)))
        cols.extend(np.tile(ids, len(ids)))
        weights.extend([1 / len(ids)] * len(ids)**2)
    return (torch.tensor(rows, device=device), torch.tensor(cols, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device))


def dual_fit(k, truth, reg, caption_groups=None, contrast=0.):
    matrix = k.clone()
    matrix.diagonal().add_(reg / (1 + contrast))
    if contrast:
        # Inverse of I + contrast * (I - P), where P averages each caption group.
        rows, cols, averages = caption_groups
        matrix[rows, cols] += (reg * contrast / (1 + contrast)) * averages
    rhs = torch.stack((truth, torch.ones_like(truth)), dim=1)
    sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))
    offset = sol[:, 0].sum() / sol[:, 1].sum()
    return sol[:, 0] - offset * sol[:, 1], offset


def prepare(features, query):
    mu = features.mean(0)
    sd = features.std(0, unbiased=False)
    sd = torch.where(sd > 0, sd, 1.)
    basis = (features - mu) / sd
    q = (query - mu) / sd
    kd, qd = gram(basis, basis), gram(q, basis)
    return mu, sd, basis, kd, distance(basis, basis, kd), qd, distance(q, basis, qd)


def to_scores(raw):
    return np.round(raw.detach().cpu().double().numpy().clip(0, 10), 2)


def infer(kernel_head, features):
    q = (features - kernel_head["mu"]) / kernel_head["sd"]
    basis = kernel_head["basis"]
    dot = gram(q, basis)
    k = kernel(dot, distance(q, basis, dot), kernel_head["gamma"])
    if kernel_head.get("pair_weight", 0.):
        k.add_(pair_gram(q, basis), alpha=kernel_head["pair_weight"])
    return to_scores(k @ kernel_head["dual"] + kernel_head["offset"])


def select(features, query, y, truth, ids, captions):
    mu, sd, basis, dot, dist, qdot, qdist = prepare(features, query)
    pair = pair_gram(basis, basis)
    qpair = pair_gram((query - mu) / sd, basis)
    masks = [ids == s for s in sorted(set(ids) - {"audiocaps"})]
    trials = []
    groups = caption_groups(captions, y.device)
    for gamma in (0., 0.25, 1., 3.):
        k = kernel(dot, dist, gamma)
        qk = kernel(qdot, qdist, gamma)
        variants = [("linear", 0., 0.)]
        if gamma:
            variants = [("kernel", 0., 0.)]
            variants.extend(("contrast", c, 0.) for c in (0.5, 2., 6.))
            variants.extend(("bilinear", 0., w) for w in (0.25, 1., 4.))
        for name, contrast, weight in variants:
            train_kernel = k + weight * pair if weight else k
            eval_kernel = qk + weight * qpair if weight else qk
            for reg in (0.1, 1., 4.):
                dual, offset = dual_fit(train_kernel, y, reg, groups, contrast)
                p = to_scores(eval_kernel @ dual + offset)
                pooled = spearmanr(truth, p).statistic
                macro = np.mean([spearmanr(truth[m], p[m]).statistic for m in masks])
                trials.append(dict(system=name, gamma=gamma, regularization=reg, contrast=contrast, pair_weight=weight,
                                   pooled=pooled, macro=macro, criterion=(pooled + macro) / 2))
    best = [max((r for r in trials if r["system"] == name), key=lambda r: r["criterion"])
            for name in ("linear", "kernel", "contrast", "bilinear")]
    return best, trials


@torch.inference_mode()
def run():
    train, x = load_split("train")
    valid, v = load_split("validation")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, v = [torch.from_numpy(with_products(raw)).to(dev) for raw in (x, v)]
    y = torch.tensor(train.average_score.to_numpy(), device=dev, dtype=x.dtype)
    inner_val = train.text.map(lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],
                                                       "big") % 5 == 0).to_numpy()
    sources = sorted(set(train.model_name) - {"audiocaps"})
    frame = valid[["wav_file_name", "text", "model_name", "average_score"]].copy()
    ref = pd.read_csv(PRIOR / "validation_predictions.csv").set_index("wav_file_name").loc[frame.wav_file_name]
    np.testing.assert_array_equal(ref.average_score, frame.average_score)
    frame["prior"] = ref.tuned_products.to_numpy()
    frame["prior_heldout"] = ref.tuned_products_heldout.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    choices, history = [], []
    for fold in ["all", *sources]:
        keep = (train.model_name != fold).to_numpy()
        fit_mask, select_mask = keep & ~inner_val, keep & inner_val
        selected, trials = select(x[fit_mask], x[select_mask], y[fit_mask], train.average_score.to_numpy()[select_mask],
                                  train.model_name.to_numpy()[select_mask], train.text.to_numpy()[fit_mask])
        history.extend(dict(fold=fold, **row) for row in trials)
        target = np.ones(len(valid), dtype=bool) if fold == "all" else (valid.model_name == fold).to_numpy()
        mu, sd, basis, dot, dist, qdot, qdist = prepare(x[keep], v[target])
        groups = caption_groups(train.text.to_numpy()[keep], y.device)
        for best in selected:
            name, gamma = best["system"], best["gamma"]
            choices.append(dict(fold=fold, **best))
            k, qk = kernel(dot, dist, gamma), kernel(qdot, qdist, gamma)
            weight = best["pair_weight"]
            if weight:
                k.add_(pair_gram(basis, basis), alpha=weight)
                qk.add_(pair_gram((v[target] - mu) / sd, basis), alpha=weight)
            dual, offset = dual_fit(k, y[keep], best["regularization"],
                                    groups, best["contrast"])
            p = to_scores(qk @ dual + offset)
            if fold == "all" and name != "linear":
                head = dict(mu=mu.cpu(), sd=sd.cpu(), basis=basis.cpu(), gamma=gamma, pair_weight=weight, dual=dual.cpu(),
                            offset=offset.cpu())
                torch.save(head, OUT / f"{name}.pt")
            frame.loc[target, name if fold == "all" else name + "_heldout"] = p
        del mu, sd, basis, dot, dist, qdot, qdist, dual, k, qk
        print("Finished", fold, flush=True)
    pd.DataFrame(choices).to_csv(OUT / "selected.csv", index=False)
    pd.DataFrame(history).to_csv(OUT / "train_only_search.csv", index=False)
    frame.to_csv(OUT / "validation_predictions.csv", index=False)
    by_source = pd.DataFrame([dict(source=s, **{
        n: spearmanr(g.average_score, g[n + "_heldout"]).statistic for n in ("prior", "linear", "kernel", "contrast", "bilinear")})
        for s, g in frame.groupby("model_name") if s in sources])
    by_source["delta"] = by_source.kernel - by_source.prior
    summary = pd.DataFrame([dict(system=n, SRCC=spearmanr(frame.average_score, frame[n]).statistic,
                                 MSE=np.mean((frame.average_score - frame[n])**2), macro=by_source[n].mean())
                            for n in ("prior", "linear", "kernel", "contrast", "bilinear")])
    summary.to_csv(OUT / "metrics.csv", index=False)
    by_source.to_csv(OUT / "heldout.csv", index=False)
    print(summary.to_string(index=False), by_source.to_string(index=False), sep="\n")


if __name__ == "__main__":
    run()
