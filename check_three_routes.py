"""Three controlled changes to the frozen phrase-centered XACLE system."""
import argparse
import os
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from alignment_ridge import META
from check_cosine_geometry import WEIGHT, similarity
from check_phrase_centering import FOLDER as PRIOR, encode_parts, local_scores, read_windows, unit
from experiment import BASE, XACLEBaselineModel, load_config
from fit_event_coverage import OUT, TEMPORAL, inputs
from kernel_alignment import distance, gram, kernel, prepare, to_scores
from temporal_audio import ORDER, clauses

FOLDER = OUT.parent / "three_routes"
STAGES = {"dual": ["dual"], "path": ["unordered_path", "ordered_path"],
          "ratings": ["mean_control", "ordinal"]}


def decode(raw, ordinal):
    if ordinal:
        # Rearrangement gives a valid decreasing survival function. Its sum is
        # the expected score and does not depend on the rearrangement order.
        raw = raw.clamp(0, 1).sort(dim=1, descending=True).values.sum(1)
    else:
        raw = raw.squeeze(1)
    return to_scores(raw)


def ordinal_solution(k, target, reg, group_ids):
    rhs = torch.cat((target, torch.ones_like(target[:, :1])), 1)
    if group_ids is None:
        k.diagonal().add_(reg)
        factor = torch.linalg.cholesky(k)
        solution = torch.cholesky_solve(rhs, factor)
        offset = solution[:, :-1].sum(0) / solution[:, -1].sum()
        return factor, solution, solution[:, :-1] - solution[:, -1:] * offset, offset

    # Exponential risk over generator means, with example-mass priors.
    counts = torch.bincount(group_ids).to(target.dtype)
    prior = counts / len(target)
    probability = prior
    matrix = k.clone()
    for _ in range(20):
        penalty = reg * prior[group_ids] / probability[group_ids]
        matrix.diagonal().copy_(k.diagonal() + penalty)
        factor = torch.linalg.cholesky(matrix)
        solution = torch.cholesky_solve(rhs, factor)
        offset = solution[:, :-1].sum(0) / solution[:, -1].sum()
        dual = solution[:, :-1] - solution[:, -1:] * offset
        loss = (penalty[:, None] * dual).square().mean(1)
        means = torch.zeros_like(counts).index_add_(0, group_ids, loss) / counts
        updated = (prior.log() + means / .05).softmax(0)
        if (updated - probability).abs().max().item() < .001:
            return factor, solution, dual, offset
        probability = torch.lerp(probability, updated, .5)
        del factor
    raise RuntimeError("GroupDRO generator weights did not converge")


def fit(training, query, group_weights, target, row, ordinal, pair_targets=None, group_ids=None, pair_strength=.4):
    mu, sd, basis, dot, dist, qdot, qdist = prepare(training[0], query[0])
    k = kernel(dot, dist, row.gamma)
    q = kernel(qdot, qdist, row.gamma)
    del dot, dist, qdot, qdist
    stats = []
    assert len(training) == len(query) == len(group_weights) + 1
    for x, v, weight in zip(training[1:], query[1:], group_weights):
        mean, scale = x.mean(0), x.std(0, unbiased=False)
        scale = torch.where(scale > 0, scale, 1.)
        z = (x - mean) / scale
        k.add_(gram(z, z), alpha=weight)
        q.add_(gram((v - mean) / scale, z), alpha=weight)
        stats.append((z, mean, scale, weight))
    factor, sol, dual, offset = ordinal_solution(k, target, row.reg, group_ids)
    if pair_targets is not None:
        assert group_ids is None
        left, right, prob, *pair_weight = pair_targets
        strength = pair_strength * len(target) / (2 * len(left))
        if pair_weight:
            strength = strength * pair_weight[0]
        base = (target - row.reg * dual).sum(1)
        # Sparse caption pairs in small source splits can require more damping.
        for step_size, iterations in ((.25,80),(.0625,400),(.02,1200)):
            shift = torch.zeros_like(base)
            for _ in range(iterations):
                change = torch.cholesky_solve(shift[:, None], factor)
                bias = change.sum() / sol[:, -1].sum()
                coef = change - sol[:, -1:] * bias
                score = base + target.shape[1] * (shift - row.reg * coef[:, 0])
                err = (torch.sigmoid((score[left]-score[right])/2) - prob) * strength
                update = torch.zeros_like(shift).index_add_(0, left, -err).index_add_(0, right, err)
                if (update-shift).abs().max().item() < .0001:
                    break
                shift = torch.lerp(shift, update, step_size)
            else:
                continue
            break
        else:
            raise RuntimeError("Pairwise objective did not converge")
        dual = dual + coef
        offset = offset + bias
    raw = q @ dual + offset
    coefs = []
    for z, mean, scale, weight in stats:
        coef = (z.T @ dual) * weight / (z.shape[1] * scale[:, None])
        coefs.append(coef)
        offset = offset - mean @ coef
    head = dict(mu=mu, sd=sd, basis=basis, gamma=float(row.gamma), dual=dual,
                offset=offset, coefs=coefs, ordinal=ordinal)
    return decode(raw, ordinal), head, raw


def predict_head(head, features):
    z = (features[0] - head["mu"]) / head["sd"]
    dot = gram(z, head["basis"])
    raw = kernel(dot, distance(z, head["basis"], dot), head["gamma"]) @ head["dual"] + head["offset"]
    assert len(features) == len(head["coefs"]) + 1
    for x, coef in zip(features[1:], head["coefs"]):
        raw += x @ coef
    return decode(raw, head["ordinal"])


def ordered_parts(caption):
    if not clauses(caption):
        return ()
    return tuple(part.strip(" ,.;:") for part in ORDER.split(caption) if part.strip(" ,.;:"))


def add_middle_parts(model, captions, lookup):
    missing = list(dict.fromkeys(p for c in captions for p in ordered_parts(c) if p not in lookup))
    for start in range(0, len(missing), 32):
        batch = missing[start:start + 32]
        vec = torch.nn.functional.normalize(model.encoder.encode_text(batch).float()).cpu().numpy()
        lookup.update(zip(batch, vec))


@lru_cache(maxsize=None)
def assignments(n_events, ordered):
    # Window 4 is a dummy that any number of missing events can share.
    rows = []
    for count in range(min(4, n_events) + 1):
        for selected in combinations(range(n_events), count):
            windows = combinations(range(4), count) if ordered else permutations(range(4), count)
            for sequence in windows:
                row = np.full(n_events, 4)
                row[list(selected)] = sequence
                rows.append(row)
    return np.asarray(rows)


def best_path(match, floor, ordered):
    n = len(match)
    utility = np.pad(match - floor, ((0, 0), (0, 1)))
    candidates = assignments(n, ordered)
    totals = utility[np.arange(n), candidates].sum(1)
    best = totals.argmax()
    return totals[best] / n, np.mean(candidates[best] == 4)


def unrelated_floor(frame, windows, lookup, means):
    # Estimate chance similarity on mismatched training captions and windows.
    captions = frame.text.to_numpy()
    examples = [(i, parts) for i, c in enumerate(captions) if (parts := ordered_parts(c))]
    rng = np.random.default_rng(91)
    i = np.array([item[0] for item in examples])
    j = rng.integers(len(frame), size=len(i))
    same = captions[j] == captions[i]
    while same.any():
        j[same] = rng.integers(len(frame), size=same.sum())
        same = captions[j] == captions[i]
    text = unit(np.stack([lookup[row[rng.integers(len(row))]] for _, row in examples]) - means[2])
    sound = unit(windows[j, rng.integers(4, size=len(i))] - means[1])
    return float(np.quantile((sound * text).sum(1), .90))


def path_features(captions, windows, lookup, means, floor, ordered):
    out = np.zeros((len(windows), 2), np.float32)
    for i, caption in enumerate(captions):
        parts = ordered_parts(caption)
        if parts:
            text = unit(np.stack([lookup[p] for p in parts]) - means[2])
            match = text @ unit(windows[i] - means[1]).T
            out[i] = best_path(match, floor, ordered)
    return out


def check_paths():
    diagonal = np.eye(3, 4)
    assert best_path(diagonal, .5, True) == (.5, 0)
    assert best_path(diagonal[::-1], .5, True)[0] < .5
    assert best_path(diagonal[::-1], .5, False) == (.5, 0)
    diagonal[1] = 0
    np.testing.assert_allclose(best_path(diagonal, .5, True), (1/3, 1/3))


def survival_targets(train):
    ratings = pd.read_csv(META / "train.csv")
    assert not ratings.duplicated(["wav_file_name", "listener_id"]).any()
    assert ratings.score.isin(range(11)).all()
    groups = ratings.groupby("wav_file_name").score
    assert (groups.size() == 4).all()
    values = np.stack(groups.apply(list).loc[train.wav_file_name])
    thresholds = np.arange(1, 11)
    target = (values[:, :, None] >= thresholds).mean(1).astype(np.float32)
    np.testing.assert_array_equal(target.sum(1), train.average_score)
    assert (np.diff(target, axis=1) <= 0).all()
    return target


def fold_features(frame, features, windows, lookup, means, device):
    am, wm, tm = means
    order, events = local_scores(frame.text, features[0].cpu().numpy(), windows, lookup, am, wm, tm)
    cosine = similarity(features[0], "centered", torch.from_numpy(am).to(device),
                        torch.from_numpy(tm).to(device), None)
    return [features[0], torch.from_numpy(order).to(device), torch.from_numpy(events).to(device), cosine]


def score_batch(name, head, model, captions, features, windows, lookup, means, extra_local=(), quality=None,
                ordered=None):
    device = features.device
    values = features.cpu().numpy()
    centered_order, events = local_scores(captions, values, windows, lookup, *means)
    if name == "dual":
        raw_order, _ = local_scores(captions, values, windows, lookup, 0, 0, 0)
        centered_order = np.column_stack((centered_order, raw_order))
    local = [torch.from_numpy(z).to(device) for z in (centered_order, events)]
    local.append(similarity(features, "centered", head["audio_mean"], head["text_mean"], None))
    if name in STAGES["path"]:
        add_middle_parts(model, captions, lookup)
        path = path_features(captions, windows, lookup, means, head["floor"], name == "ordered_path")
        local.append(torch.from_numpy(path).to(device))
    blocks = [features, *local, *extra_local]
    if head.get("extra_recipe") is not None:
        from check_optimization_sprint import extra_features
        blocks.append(extra_features(blocks, head["extra_recipe"]))
    if "quality_recipe" in head:
        from check_optimization_sprint import quality_features
        blocks.extend(quality_features(blocks[:8], quality, head["quality_recipe"]))
    if "gate_name" in head:
        from check_optimization_sprint import gated_features

        blocks.append(gated_features(blocks[:8], quality, captions, head["extra_recipe"],
                                     head["quality_recipe"], head["gate_name"]))
    if "retrieval_banks" in head:
        from audio_caption_retrieval import retrieved_scores

        blocks.extend(retrieved_scores(blocks[bank["index"]], captions, bank) for bank in head["retrieval_banks"])
    if "ordered_width" in head:
        blocks.append(ordered[:, :head["ordered_width"]])
    if "domain_latent" in head:
        from alignment_domain_features import domain_features

        blocks.append(domain_features(blocks[:8],head["domain_latent"]))
    if "projections" in head or "mlp_stats" in head:
        from check_finelap_generalization import predict_experiment
        return predict_experiment(head, blocks, captions)
    return predict_head(head, blocks)


@torch.inference_mode()
def run(stage):
    FOLDER.mkdir(exist_ok=True)
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE / "hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    device = cfg["device"]
    train, x = inputs("train", device)
    valid, v = inputs("validation", device)
    wtrain, wvalid = read_windows("train", train), read_windows("validation", valid)
    model = XACLEBaselineModel(cfg).to(device).eval()
    lookup = encode_parts(model, list(train.text) + list(valid.text))
    if stage == "path":
        check_paths()
        add_middle_parts(model, list(train.text) + list(valid.text), lookup)
    del model
    old = pd.read_csv(PRIOR / "predictions.csv")
    np.testing.assert_array_equal(valid.wav_file_name, old.wav_file_name)
    frame = old[["wav_file_name", "text", "average_score", "model_name", "both", "both_heldout"]].copy()
    frame["has_order"] = frame.text.map(lambda c: bool(clauses(c)))
    params = pd.read_csv(TEMPORAL / "selected.csv").set_index("fold")
    weights = pd.read_csv(OUT / "selected.csv").set_index("fold")
    if stage == "ratings":
        survival = survival_targets(train)
    for fold, row in params.iterrows():
        keep = train.model_name.to_numpy() != fold
        take = np.ones(len(valid), bool) if fold == "all" else valid.model_name.to_numpy() == fold
        suffix = "" if fold == "all" else "_heldout"
        tx, vx = [z[keep] for z in x], [z[take] for z in v]
        first = ~train.text[keep].duplicated().to_numpy()
        means = (tx[0][:, :768].mean(0).cpu().numpy(),
                 wtrain[keep].mean(axis=(0, 1), dtype=np.float64).astype(np.float32),
                 tx[0][first, 768:1536].mean(0).cpu().numpy())
        datasets = ((train[keep], tx, wtrain[keep]), (valid[take], vx, wvalid[take]))
        tr, va = [fold_features(f, z, w, lookup, means, device) for f, z, w in datasets]
        if stage == "path":
            floor = unrelated_floor(train[keep], wtrain[keep], lookup, means)
        y = torch.as_tensor(train.average_score[keep].to_numpy(), dtype=torch.float32, device=device)[:, None]
        base_weights = [row.direction, weights.loc[fold, "coverage"], WEIGHT]
        base = frame.loc[take, "both" + suffix].to_numpy()
        systems = (["replay"] if stage == "dual" else []) + STAGES[stage]
        for name in systems:
            a, b, strengths, target = tr.copy(), va.copy(), base_weights.copy(), y
            if name == "dual":
                # Equal total direction weight across treatments.
                a[1], b[1] = torch.cat((a[1], tx[1]), 1), torch.cat((b[1], vx[1]), 1)
            if stage == "path":
                for data, (f, _, w) in zip((a, b), datasets):
                    path = path_features(f.text, w, lookup, means, floor, name == "ordered_path")
                    data.append(torch.from_numpy(path).to(device))
                strengths.append(WEIGHT)
            if name == "mean_control":
                # Preserve the mean but erase all information on listener disagreement.
                target = (y - torch.arange(10, device=device)).clamp(0, 1)
            if name == "ordinal":
                target = torch.from_numpy(survival[keep]).to(device)
            pred, head, raw = fit(a, b, strengths, target, row, stage == "ratings")
            if name == "replay" or stage == "ratings":
                # Without the probability bounds, linear multi-output ridge must
                # reproduce regression on the sum of the ten binary targets.
                check = to_scores(raw.sum(1))
                assert np.max(np.abs(check - base)) < .01001
            if name == "replay":
                continue
            assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 10)).all()
            frame.loc[take, name + suffix] = pred
            if fold == "all":
                assert np.max(np.abs(predict_head(head, b) - pred)) < .01001
                head.update({k: torch.from_numpy(m) for k, m in
                             zip(("audio_mean", "window_mean", "text_mean"), means)})
                if stage == "path":
                    head["floor"] = floor
                torch.save(head, FOLDER / f"{name}.pt")
            print(stage, fold, name, round(spearmanr(valid.average_score[take], pred).statistic, 5), flush=True)
            del head, raw
    frame.to_csv(FOLDER / f"{stage}.csv", index=False)
    for name in ["both", *STAGES[stage]]:
        held = frame[frame.model_name != "audiocaps"].groupby("model_name")
        macro = np.mean([spearmanr(g.average_score, g[name + "_heldout"]).statistic for _, g in held])
        sub = frame[frame.has_order]
        print(name, "overall/order/macro", spearmanr(frame.average_score, frame[name]).statistic,
              spearmanr(sub.average_score, sub[name]).statistic, macro, flush=True)


def report():
    data = pd.read_csv(FOLDER / "dual.csv")
    for stage in ("path", "ratings"):
        extra = pd.read_csv(FOLDER / f"{stage}.csv")
        np.testing.assert_array_equal(data.wav_file_name, extra.wav_file_name)
        data = data.join(extra[[c for c in extra if c not in data]])
    names = ["both", *STAGES["dual"], *STAGES["path"], *STAGES["ratings"]]
    full = data[["average_score", *names]].to_numpy()
    held = data[["average_score", *(s + "_heldout" for s in names)]].to_numpy()
    ids, marked = data.model_name.to_numpy(), data.has_order.to_numpy()
    sources = sorted(set(ids) - {"audiocaps"})

    def corr(array):
        return np.corrcoef(rankdata(array, axis=0).T)[0, 1:]

    def metrics(ix):
        macro = np.mean([corr(held[ix[ids[ix] == s]]) for s in sources], axis=0)
        return np.stack([corr(full[ix]), corr(full[ix[marked[ix]]]), macro])

    labels = ("overall", "explicit_order", "heldout_macro")
    point = metrics(np.arange(len(data)))
    groups = list(data.groupby("text").indices.values())
    rng = np.random.default_rng(42)
    boot = np.stack([metrics(np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))]))
                     for _ in range(2000)])
    comparisons = [(i, 0) for i in range(1, len(names))] + [(3, 2), (5, 4)]
    rows = []
    for i, j in comparisons:
        lo, hi = np.quantile(boot[:, :, i] - boot[:, :, j], [.025, .975], axis=0)
        for k, metric in enumerate(labels):
            rows.append(dict(system=names[i], baseline=names[j], metric=metric, srcc=point[k, i],
                             delta=point[k, i]-point[k, j], low=lo[k], high=hi[k]))
    pd.DataFrame(rows).to_csv(FOLDER / "paired.csv", index=False)
    stats = pd.DataFrame(point.T, index=names, columns=labels)
    stats["mse"] = ((full[:, 1:] - full[:, :1])**2).mean(0)
    stats.to_csv(FOLDER / "metrics.csv", index_label="system")
    print(stats.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "report"])
    stage = parser.parse_args().stage
    if stage == "report":
        report()
    else:
        run(stage)
