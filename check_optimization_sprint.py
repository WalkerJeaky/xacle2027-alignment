"""Compare ranking targets and cross-scale features on the XACLE development set."""
import argparse
import hashlib
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from check_phrase_centering import cached_parts
from check_external_srcc import DEST, FINELAP
from check_finelap_generalization import read_data
from check_laion_srcc import (
    BASE, DEV, OUT, TEMPORAL, WEIGHT,
    fit, fold_features, predict_head, survival_targets, train_attention,
)
from check_three_routes import decode
from kernel_alignment import gram, kernel, prepare
from relate_supervision import auxiliary_scores, calibrated_targets

RESULTS = OUT.parent / "optimization_sprint"
SYSTEMS = ("mean", "rank_cdf", "interaction", "rank_interaction", "summary_rbf")
REFINED = ("interaction_cv", "reliability", "reliability_interaction")
KERNEL_VARIANTS = ("kernel_cv", "interaction_kernel_cv")
BRANCH_VARIANTS = ("laion_rbf", "reliability_kernel", "reliability_interaction_kernel")
MULTIVIEW_VARIANTS = ("view_weights_cv", "view_weights_source_cv")
PAIR_VARIANTS = ("cross_source_rank", "caption_rank")
QUALITY_VARIANTS = ("quality_additive", "quality_interactions")
QUALITY_FOLLOWUP = ("quality_caption_rank", "quality_cross_source_rank", "quality_group_dro")
RANK_MIX_VARIANTS = ("quality_rank_mix", "quality_agreement_rank")
GATE_VARIANTS = ("quality_caption_gate", "quality_acoustic_gate")
ORDER_VARIANTS = ("quality_order_coverage", "quality_ordered_frames")
GATE_ORDERED = "quality_acoustic_gate_ordered_frames"
GATE_NO_RANK = "quality_acoustic_gate_no_rank"
RETRIEVAL_VARIANTS = ("quality_caption_retrieval", "quality_dual_caption_retrieval")
DOMAIN_VARIANTS = ("quality_latent_control", "quality_latent_grl")
INTERACTION_GRID = (0., .01, .03, .1, .3)
KERNEL_GAMMA = (.3, 1., 3., 8.)
KERNEL_REG = (.25, 1., 4., 16.)


def summary_features(blocks):
    """Separate whole-clip agreement from regional and temporal evidence."""
    m2d, order, coverage, centered, attention, laion, pe, fine = blocks
    laion_cosine = 2 * ((laion.shape[1] - 1) // 3)
    global_summary = torch.cat([m2d[:, 1536:1537], centered,
                                laion[:, laion_cosine:laion_cosine+1], fine[:, :1]], dim=1)
    local_summary = torch.cat([order, coverage, attention, pe, fine[:, 1:]], dim=1)
    return global_summary, local_summary


def extra_features(blocks, recipe):
    scores = blocks[5] if recipe.get("laion_only", False) else torch.cat(summary_features(blocks), dim=1)
    z = ((scores - recipe["mean"]) / recipe["scale"]).clamp(-4, 4)
    if "rff" in recipe:
        return (z @ recipe["rff"] + recipe["phase"]).cos()
    return (z[:, :4, None] * z[:, None, 4:]).flatten(1)


def fit_recipe(blocks, nonlinear, laion_only=False):
    scores = blocks[5] if laion_only else torch.cat(summary_features(blocks), dim=1)
    recipe = dict(mean=scores.mean(0), scale=scores.std(0, unbiased=False).clamp_min(1e-6))
    if nonlinear:
        # Approximate an RBF on standardized summaries or the full LAION feature block.
        rng = torch.Generator(device="cpu").manual_seed(507)
        width = 1024 if laion_only else 512
        recipe["laion_only"] = laion_only
        recipe["rff"] = (torch.randn(scores.shape[1], width, generator=rng) *
                         (2 / scores.shape[1])**.5).to(scores.device)
        recipe["phase"] = (2 * torch.pi * torch.rand(width, generator=rng)).to(scores.device)
    return recipe


def quality_features(blocks, values, recipe):
    """Let the single scoring head learn quality-dependent semantic corrections."""
    if not recipe:
        return [values]
    whole, _ = summary_features(blocks)
    quality = ((values - recipe["quality_mean"]) / recipe["quality_scale"]).clamp(-4, 4)
    semantic = ((whole - recipe["whole_mean"]) / recipe["whole_scale"]).clamp(-4, 4)
    return [values, (quality[:, :, None] * semantic[:, None, :]).flatten(1)]


def quality_parameters(blocks, values):
    whole, _ = summary_features(blocks)
    return dict(quality_mean=values.mean(0), quality_scale=values.std(0, unbiased=False).clamp_min(1e-6),
                whole_mean=whole.mean(0), whole_scale=whole.std(0, unbiased=False).clamp_min(1e-6))


def gated_features(blocks, values, captions, recipe, quality_recipe, name):
    summary = torch.cat(summary_features(blocks), dim=1)
    standardized = ((summary - recipe["mean"]) / recipe["scale"]).clamp(-4, 4)
    if name == "quality_caption_gate":
        from check_preference_location import parts_for
        from temporal_audio import clauses

        strength = [(min(len(parts_for(c)) - 1, 3) / 3 + bool(clauses(c))) - 1 for c in captions]
        gate = summary.new_tensor(strength)
    else:
        quality = (values - quality_recipe["quality_mean"]) / quality_recipe["quality_scale"]
        gate = (.5 * quality[:, 2:].sum(1)).tanh()
    return standardized * gate[:, None]


def training_target(target, raw_scores):
    """Mix the original RELATE-augmented mean with pooled training percentiles."""
    percentile = (rankdata(raw_scores, method="average") - .5) * (10 / len(raw_scores))
    original = target.sum(1, keepdim=True)
    return .5 * original + .5 * original.new_tensor(percentile[:, None])


def ranking_pairs(frame, targets):
    """Prefer locally hard score comparisons and caption-controlled comparisons."""
    y = frame.average_score.to_numpy()
    source = frame.model_name.to_numpy()
    rng = np.random.default_rng(91)
    a = np.repeat(np.arange(len(y)),24)
    b = rng.integers(len(y),size=len(a))
    gap = abs(y[a]-y[b])
    keep = (gap >= .5) & (gap <= 2.5) & (source[a] != source[b])
    pairings = [(a[keep],b[keep])]
    group_pairs = []
    for ids in frame.groupby("text",sort=False).indices.values():
        i,j = np.triu_indices(len(ids),1)
        use = abs(y[ids[i]]-y[ids[j]]) >= .5
        group_pairs.extend(zip(ids[i[use]],ids[j[use]]))
    pairings.append(np.asarray(group_pairs,dtype=np.int64).reshape(-1,2).T)
    mass = torch.cat([1-targets[:,:1], targets[:,:-1]-targets[:,1:], targets[:,-1:]],dim=1)
    result = {}
    for name, (a,b) in zip(PAIR_VARIANTS,pairings):
        i,j = (torch.as_tensor(indices,device=targets.device) for indices in (a,b))
        left,right = mass[i],mass[j]
        soft = (left*(right.cumsum(1)-.5*right)).sum(1)
        result[name] = i,j,soft
    return result


def mix_pairs(pair_sets, agreement, sources=None):
    """Give caption-controlled and cross-source comparisons equal loss mass."""
    left, right, probability = [torch.cat(fields) for fields in zip(*pair_sets)]
    if not len(probability):
        return None
    weights = []
    if sources is not None:
        n_sources=int(sources.max().item())+1
    for i,j,p in pair_sets:
        if not len(p):
            continue
        confidence = (2 * (p - .5).abs()).clamp_min(.1) if agreement else torch.ones_like(p)
        if sources is not None:
            first,second=sources[i],sources[j]
            group=torch.minimum(first,second)*n_sources+torch.maximum(first,second)
            counts=torch.bincount(group)
            # Drop only part of the imbalance and keep very small strata from dominating.
            floor=counts[counts>0].float().median()*.1
            confidence=confidence*(counts[group].float()+floor).rsqrt()
        weights.append(confidence / confidence.sum())
    return left, right, probability, torch.cat(weights) * (len(probability) / len(pair_sets))


def attach_extra(train, valid, weights, recipe, weight):
    if weight == 0:
        return train, valid, weights
    return [*train, extra_features(train, recipe)], [*valid, extra_features(valid, recipe)], [*weights, weight]


def reliability_penalty(target, parameters):
    """Use observed disagreement relative to other examples in the same score band."""
    mean = target.sum(1)
    k = torch.arange(1, target.shape[1]+1, device=target.device)
    variance = (target @ (2*k-1).float() - mean.square()).clamp_min(0)
    bands = (mean/2).long().clamp(max=4)
    expected = variance.clone()
    for band in bands.unique():
        mask = bands == band
        expected[mask] = variance[mask].mean()
    weights = ((expected+1)/(variance+1)).sqrt().clamp(.55, 1.65)
    return SimpleNamespace(gamma=parameters.gamma, reg=parameters.reg*weights.mean()/weights)


def inner_score(labels, scores, sources):
    overall = spearmanr(labels, scores).statistic
    by_source = [spearmanr(labels[sources==s],scores[sources==s]).statistic
                 for s in sorted(set(sources)-{"audiocaps"})]
    return .5*(overall+np.mean(by_source))


def kernel_grid(train, valid, weights, target, labels, sources):
    """Reuse the feature Grams while scoring candidate Gaussian widths and penalties."""
    _, _, _, linear, dist, qlinear, qdist = prepare(train[0], valid[0])
    for x, v, weight in zip(train[1:], valid[1:], weights):
        mean, scale = x.mean(0), x.std(0, unbiased=False)
        scale = torch.where(scale>0,scale,1.)
        z = (x-mean)/scale
        linear.add_(gram(z,z),alpha=weight)
        qlinear.add_(gram((v-mean)/scale,z),alpha=weight)
    grid = {}
    rhs = torch.cat((target,torch.ones_like(target[:,:1])),dim=1)
    for gamma in KERNEL_GAMMA:
        base = linear + torch.exp(-gamma*dist)
        query = qlinear + torch.exp(-gamma*qdist)
        for reg in KERNEL_REG:
            matrix = base.clone()
            matrix.diagonal().add_(reg)
            solution = torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))
            del matrix
            offset = solution[:,:-1].sum(0)/solution[:,-1].sum()
            dual = solution[:,:-1] - solution[:,-1:]*offset
            grid[(gamma,reg)] = inner_score(labels,decode(query@dual+offset,True),sources)
    return grid


def view_grams(train, valid, fixed, gamma):
    _, _, _, dot, dist, qdot, qdist = prepare(train[0], valid[0])
    base, query = kernel(dot, dist, gamma), kernel(qdot, qdist, gamma)
    del dot, dist, qdot, qdist
    variable = []
    for j, (x, v) in enumerate(zip(train[1:], valid[1:])):
        mean, scale = x.mean(0), x.std(0, unbiased=False)
        scale = torch.where(scale > 0, scale, 1.)
        z = (x-mean)/scale
        pair = gram(z,z), gram((v-mean)/scale,z)
        if j < len(fixed):
            base.add_(pair[0],alpha=fixed[j])
            query.add_(pair[1],alpha=fixed[j])
        else:
            variable.append(pair)
    return base, query, variable


def view_prediction(design, settings, target):
    base, query, variable = design
    k, q = base.clone(), query.clone()
    for (a,b), weight in zip(variable,settings[:-1]):
        k.add_(a,alpha=weight)
        q.add_(b,alpha=weight)
    k.diagonal().add_(settings[-1])
    rhs = torch.cat([target,torch.ones_like(target[:,:1])],1)
    s = torch.cholesky_solve(rhs,torch.linalg.cholesky(k))
    offset = s[:,:-1].sum(0)/s[:,-1].sum()
    return decode(q @ (s[:,:-1]-s[:,-1:]*offset)+offset,True)


def select_views(splits, initial):
    """One coordinate pass, using only training captions in both inner splits."""
    multipliers = (.5, 1., 2., 4.)
    ranges = [tuple(base*m for m in multipliers) for base in initial]
    ranges[3] = (0., .01, .03, .10)
    best = initial
    seen = {}

    def quality(settings):
        if settings not in seen:
            points = []
            for grams,y,labels,sources,held_sources in splits:
                p = view_prediction(grams,settings,y)
                if held_sources:
                    holdout = [spearmanr(labels[sources==name],p[sources==name]).statistic
                               for name in held_sources]
                    points.append(.5*(spearmanr(labels,p).statistic+np.mean(holdout)))
                else:
                    points.append(inner_score(labels,p,sources))
            seen[settings] = float(np.mean(points))
        return seen[settings]

    for i, choices in enumerate(ranges):
        best = max((best,*(best[:i]+(value,)+best[i+1:] for value in choices)),key=quality)
    return best, quality(best), len(seen)


def summarize(frame, systems, destination, reference="finelap_cv"):
    names = (reference, *(name for name in ("finelap_cv", "finelap_clip_cv", *systems) if name != reference))
    y = frame[["average_score", *names]].to_numpy()
    held = frame[["average_score", *(name+"_heldout" for name in names)]].to_numpy()
    sources = frame.model_name.to_numpy()
    folds = sorted(set(sources) - {"audiocaps"})
    groups = list(frame.groupby("text").indices.values())

    def correlations(values):
        return np.corrcoef(rankdata(values, axis=0).T)[0, 1:]

    def metrics(rows):
        return np.stack([correlations(y[rows]),
                         np.mean([correlations(held[rows[sources[rows] == fold]]) for fold in folds], axis=0)])

    point = metrics(np.arange(len(frame)))
    rng = np.random.default_rng(42)
    draws = np.array([metrics(np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))]))
                      for _ in range(2000)])
    rows = []
    for j, system in enumerate(names[1:], 1):
        lower, upper = np.quantile(draws[:, :, j] - draws[:, :, 0], [.025, .975], axis=0)
        for i, scope in enumerate(("validation", "heldout_macro")):
            rows.append(dict(system=system, reference=names[0], scope=scope, srcc=point[i, j],
                             delta=point[i, j]-point[i, 0], low_95=lower[i], high_95=upper[i]))
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(destination/"paired.csv", index=False)
    per_source = [{"generator": fold, **dict(zip(names, correlations(held[sources == fold])))} for fold in folds]
    pd.DataFrame(per_source).to_csv(destination/"generators.csv", index=False)


@torch.no_grad()
def run(stage="initial"):
    destination = RESULTS.with_name({"initial":"optimization_sprint", "refine":"optimization_refinement",
                                     "kernel":"optimization_kernel", "branch":"optimization_branch",
                                     "multiview":"optimization_multiview",
                                     "pair_rank":"optimization_pair_rank",
                                     "quality":"optimization_quality",
                                     "quality_followup":"optimization_quality_followup",
                                     "sequence":"optimization_sequence",
                                     "speech":"optimization_speech",
                                     "rank_mix":"optimization_rank_mix",
                                     "tacos_transfer":"optimization_tacos_transfer",
                                     "gating":"optimization_gating",
                                     "rank_strength":"optimization_rank_strength",
                                     "ordered_frames":"optimization_ordered_frames",
                                     "gate_ordered":"optimization_gate_ordered",
                                     "gate_no_rank":"optimization_gate_no_rank",
                                     "rank_gate":"optimization_rank_gate",
                                     "retrieval":"optimization_caption_retrieval",
                                     "domain":"optimization_domain",
                                     "source_balanced_rank":"optimization_source_balanced_rank",
                                     "retrieval_gate":"optimization_retrieval_gate",
                                     "retrieval_confidence":"optimization_retrieval_confidence"}[stage])
    destination.mkdir(exist_ok=True)
    os.chdir(BASE)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HOME=str(BASE/"hf_cache"), OMP_NUM_THREADS="2")
    frames, globals_, windows, maps, branches = read_data(False)
    train, valid = frames
    lookup = cached_parts([*train.text, *valid.text],DEV)
    target = torch.from_numpy(survival_targets(train)).to(DEV)
    aux = auxiliary_scores(DEST, train)
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    coverage = pd.read_csv(OUT/"selected.csv").set_index("fold").coverage
    laion = pd.read_csv(DEST/"human_weights.csv").set_index(["fold", "branch"]).weight
    pe = pd.read_csv(DEST/"pe_weights.csv").set_index(["fold", "branch"]).weight
    fine = pd.read_csv(FINELAP/"finelap_weights.csv").set_index(["fold", "branch"]).weight
    frame = pd.read_csv(FINELAP/"finelap_predictions.csv")
    np.testing.assert_array_equal(frame.wav_file_name, valid.wav_file_name)
    halves = np.array([hashlib.sha256(c.encode()).digest()[1] % 2 for c in train.text])
    selected = []
    uses_sequence = stage in ("sequence", "tacos_transfer")
    uses_order = stage in ("ordered_frames", "gate_ordered")
    uses_gate = stage in ("gating", "rank_gate", "source_balanced_rank", "retrieval_gate",
                          "retrieval_confidence", "gate_ordered", "gate_no_rank")
    uses_quality = (uses_sequence or uses_order or uses_gate
                    or stage in ("quality", "quality_followup", "speech", "rank_mix",
                                 "rank_strength", "retrieval", "domain"))
    if stage in ("branch","multiview","pair_rank") or uses_quality:
        branch_params = pd.read_csv(RESULTS.with_name("optimization_kernel")/"selected.csv").set_index(["fold","system"])

    reference = "finelap_cv"
    if uses_quality:
        from extract_audiobox import read_scores

        qualities = [read_scores(split, data, DEV)
                     for split, data in zip(("train", "validation"), frames)]
        if stage == "quality":
            anchor = pd.read_csv(RESULTS.with_name("optimization_kernel")/"predictions.csv")
            reference = "interaction_kernel_cv"
        elif stage == "retrieval_confidence":
            anchor = pd.read_csv(RESULTS.with_name("optimization_retrieval_gate")/"predictions.csv")
            reference = "quality_dual_retrieval_acoustic_gate"
        elif stage == "retrieval_gate":
            anchor = pd.read_csv(RESULTS.with_name("optimization_caption_retrieval")/"predictions.csv")
            reference = "quality_dual_caption_retrieval"
        elif stage in ("source_balanced_rank", "gate_ordered", "gate_no_rank"):
            anchor = pd.read_csv(RESULTS.with_name("optimization_rank_gate")/"predictions.csv")
            reference = "quality_agreement_acoustic_gate"
        elif stage in ("rank_strength", "ordered_frames", "rank_gate", "retrieval", "domain"):
            anchor = pd.read_csv(RESULTS.with_name("optimization_rank_mix")/"predictions.csv")
            reference = "quality_agreement_rank"
        elif stage in ("rank_mix", "gating"):
            anchor = pd.read_csv(RESULTS.with_name("optimization_quality_followup")/"predictions.csv")
            reference = "quality_caption_rank"
        elif stage == "tacos_transfer":
            anchor = pd.read_csv(RESULTS.with_name("optimization_sequence")/"predictions.csv")
            reference = "quality_frame_attention"
        else:
            anchor = pd.read_csv(RESULTS.with_name("optimization_quality")/"predictions.csv")
            reference = "quality_interactions"
        np.testing.assert_array_equal(anchor.wav_file_name, valid.wav_file_name)
        for suffix in ("", "_heldout"):
            frame[reference + suffix] = anchor[reference + suffix]

    if uses_sequence:
        from finelap_frame_attention import feature_fit, load_frames

        sequence_inputs = [load_frames(split, data) for split, data in zip(("train", "validation"), frames)]
        projection = None
        if stage == "tacos_transfer":
            projection = torch.load(RESULTS.with_name("tacos")/"frame_projection.pt",
                                    weights_only=True,map_location=DEV)

    if stage == "speech":
        from check_whisper_speech import read_scores as read_speech_scores

        speech_inputs = [read_speech_scores(split, data, DEV)
                         for split, data in zip(("train", "validation"), frames)]

    if uses_order:
        from finelap_ordered_features import ordered_features

        order_inputs = ordered_features(frames, DEV)
        frame["explicit_order"] = order_inputs[1][1]

    if stage in ("retrieval", "retrieval_gate", "retrieval_confidence"):
        from audio_caption_retrieval import (apply_reliability, audio_caption_bank,
                                             retrieval_reliability, retrieved_scores)

        banks=[audio_caption_bank(block,train,index) for block,index in
               ((globals_[0],0),(branches[0][0],5))]
        retrieval=[]
        for f,global_,branch in zip(frames,globals_,branches):
            retrieval.append([retrieved_scores(x,f.text,bank,include_confidence=stage=="retrieval_confidence")
                              for x,bank in zip((global_,branch[0]),banks)])

    def design(keep, split, take):
        raw = globals_[0][keep]
        unique = ~train.text[keep].duplicated().to_numpy()
        means = (raw[:, :768].mean(0).cpu().numpy(),
                 windows[0][keep].mean((0, 1), dtype=np.float64).astype(np.float32),
                 raw[unique, 768:1536].mean(0).cpu().numpy())
        a, b = [fold_features(frames[s][mask], [globals_[s][mask]], windows[s][mask], lookup, means, DEV)
                for s, mask in ((0, keep), (split, take))]
        with torch.enable_grad():
            attention_train, attention_val, attention = train_attention(
                maps[0][keep], maps[split][take], target[keep], False, DEV)
        a.extend([attention_train, *(block[keep] for block in branches[0])])
        b.extend([attention_val, *(block[take] for block in branches[split])])
        return a, b, attention, means

    folds = params.loc[["all"]] if stage == "gate_no_rank" else params
    for fold, row in folds.iterrows():
        keep = train.model_name.ne(fold).to_numpy()
        take = np.ones(len(valid), dtype=bool) if fold == "all" else valid.model_name.eq(fold).to_numpy()
        weights = [row.direction, coverage[fold], WEIGHT, WEIGHT,
                   laion.loc[(fold, "laion")], pe.loc[(fold, "pe")], fine.loc[(fold, "finelap")]]
        tuned_views = {}
        pair_strength = .4
        if stage == "refine":
            quality = np.zeros(len(INTERACTION_GRID))
            for half in (0, 1):
                tr, va = keep & (halves!=half), keep & (halves==half)
                a, b, _, _ = design(tr, 0, va)
                y = calibrated_targets(aux, train, target, tr)
                recipe = fit_recipe(a, False)
                for j, weight in enumerate(INTERACTION_GRID):
                    x1, x2, w = attach_extra(a, b, weights, recipe, weight)
                    p, _, _ = fit(x1, x2, w, y, row, True)
                    quality[j] += inner_score(train.average_score[va].to_numpy(), p, train.model_name[va].to_numpy())/2
            strength = INTERACTION_GRID[int(quality.argmax())]
            selected.append(dict(fold=fold, strength=strength, **dict(zip(map(str,INTERACTION_GRID),quality))))
            print(fold,"selected interaction strength",strength,flush=True)
        elif stage == "kernel":
            quality = {name: {} for name in KERNEL_VARIANTS}
            for half in (0,1):
                tr, va = keep & (halves!=half), keep & (halves==half)
                a, b, _, _ = design(tr, 0, va)
                y = calibrated_targets(aux,train,target,tr)
                labels, sources = train.average_score[va].to_numpy(), train.model_name[va].to_numpy()
                for system, strength in zip(KERNEL_VARIANTS,(0.,.03)):
                    recipe = fit_recipe(a,False)
                    x1,x2,w = attach_extra(a,b,weights,recipe,strength)
                    for keys, value in kernel_grid(x1,x2,w,y,labels,sources).items():
                        quality[system][keys] = quality[system].get(keys,0.)+value/2
            tuned = {}
            for system in KERNEL_VARIANTS:
                gamma,reg = max(quality[system], key=quality[system].get)
                tuned[system] = SimpleNamespace(gamma=gamma,reg=reg)
                selected.append(dict(fold=fold,system=system,gamma=gamma,reg=reg,inner=quality[system][(gamma,reg)]))
                print(fold,system,"selected",gamma,reg,flush=True)
        elif stage == "multiview":
            crossed = branch_params.loc[(fold,"interaction_kernel_cv")]
            initial = (*weights[4:],.03,float(crossed.reg))
            sources = train.model_name.to_numpy()
            generators = sorted(set(sources[keep])-{"audiocaps"})
            for system, domain_split in zip(MULTIVIEW_VARIANTS,(False,True)):
                its_splits = []
                for half in (0,1):
                    tr,va = keep & (halves!=half),keep & (halves==half)
                    held_sources = generators[half::2][:2] if domain_split else []
                    tr &= ~np.isin(sources,held_sources)
                    a,b,_,_ = design(tr,0,va)
                    y = calibrated_targets(aux,train,target,tr)
                    recipe = fit_recipe(a,False)
                    x1,x2,_ = attach_extra(a,b,weights,recipe,.03)
                    grams = view_grams(x1,x2,weights[:4],crossed.gamma)
                    its_splits.append((grams,y,train.average_score[va].to_numpy(),sources[va],held_sources))
                settings, quality, trials = select_views(its_splits,initial)
                del its_splits, grams
                tuned_views[system] = settings
                selected.append(dict(fold=fold,system=system,**dict(zip(("laion","pe","fine","interaction","reg"),settings)),
                                     inner_quality=quality,trials=trials))
                print(fold,system,settings,round(quality,6),flush=True)
        if stage == "rank_strength":
            crossed = branch_params.loc[(fold,"interaction_kernel_cv")]
            sources = train.model_name.to_numpy()
            available = sorted(set(sources[keep])-{"audiocaps"})
            strengths = (.4, .2, .8)
            inner = {w:[] for w in strengths}
            for half in (0,1):
                held = available[half::2][:2]
                tr = keep & (halves != half) & ~np.isin(sources,held)
                va = keep & (halves == half)
                x,z,_,_=design(tr,0,va)
                y=calibrated_targets(aux,train,target,tr)
                train_q,query_q=qualities[0][tr],qualities[0][va]
                q=quality_parameters(x,train_q)
                u,v,w=attach_extra(x,z,weights,fit_recipe(x,False),.03)
                u,v=[*u,*quality_features(x,train_q,q)],[*v,*quality_features(z,query_q,q)]
                pairs=mix_pairs(tuple(ranking_pairs(train[tr],target[tr]).values()),True)
                labels=train.average_score[va].to_numpy()
                for strength in strengths:
                    prediction,_,_=fit(u,v,[*w,.03,.03],y,crossed,True,pair_targets=pairs,pair_strength=strength)
                    holdout=[spearmanr(labels[sources[va]==name],prediction[sources[va]==name]).statistic
                             for name in held]
                    inner[strength].append(.5*(spearmanr(labels,prediction).statistic+np.mean(holdout)))
            qualities_by_strength={w:np.mean(values) for w,values in inner.items()}
            pair_strength=max(qualities_by_strength,key=qualities_by_strength.get)
            selected.append(dict(fold=fold,strength=pair_strength,**{str(w):v for w,v in qualities_by_strength.items()}))
            print(fold,"pair_strength",pair_strength,flush=True)
        a, b, attention, means = design(keep, 1, take)
        ordinal = calibrated_targets(aux, train, target, keep)
        suffix = "" if fold == "all" else "_heldout"
        control, _, _ = fit(a,b,weights,ordinal,row,True)
        assert np.max(abs(control-frame.loc[take, "finelap_cv"+suffix])) < .01001
        interaction = fit_recipe(a, False)
        pair_targets = {}
        if stage == "refine":
            weighted = reliability_penalty(target[keep], row)
            variants = (("interaction_cv", ordinal, interaction, strength, row),
                        ("reliability", ordinal, None, 0., weighted),
                        ("reliability_interaction", ordinal, interaction, strength, weighted))
        elif stage == "kernel":
            variants = tuple((name,ordinal,interaction,strength,tuned[name])
                             for name,strength in zip(KERNEL_VARIANTS,(0.,.03)))
        elif stage == "branch":
            # Reuse training-selected kernel parameters to isolate each follow-up change.
            recipe = fit_recipe(a,True,laion_only=True)
            plain = branch_params.loc[(fold,"kernel_cv")]
            crossed = branch_params.loc[(fold,"interaction_kernel_cv")]
            variants = (("laion_rbf",ordinal,recipe,.1,plain),
                        ("reliability_kernel",ordinal,None,0.,reliability_penalty(target[keep],plain)),
                        ("reliability_interaction_kernel",ordinal,interaction,.03,
                         reliability_penalty(target[keep],crossed)))
        elif stage == "multiview":
            variants = tuple((name,ordinal,interaction,tuned_views[name][3],
                              SimpleNamespace(gamma=crossed.gamma,reg=tuned_views[name][4]))
                             for name in MULTIVIEW_VARIANTS)
        elif stage == "pair_rank":
            crossed = branch_params.loc[(fold,"interaction_kernel_cv")]
            pair_targets = ranking_pairs(train[keep],target[keep])
            variants = tuple((name,ordinal,interaction,.03,crossed) for name in PAIR_VARIANTS)
        elif uses_quality:
            crossed = branch_params.loc[(fold,"interaction_kernel_cv")]
            quality_train, quality_valid = qualities[0][keep], qualities[1][take]
            quality_recipe = quality_parameters(a, quality_train)
            names = {"quality": QUALITY_VARIANTS, "quality_followup": QUALITY_FOLLOWUP,
                     "sequence": ("quality_frame_attention",), "speech": ("quality_whisper",),
                     "rank_mix": RANK_MIX_VARIANTS,
                     "tacos_transfer": ("quality_tacos_attention",), "gating": GATE_VARIANTS,
                     "rank_strength": ("quality_tuned_rank_strength",),
                     "ordered_frames": ORDER_VARIANTS,
                     "gate_ordered": (GATE_ORDERED,),
                     "gate_no_rank": (GATE_NO_RANK,),
                     "rank_gate": ("quality_agreement_acoustic_gate",),
                     "retrieval": RETRIEVAL_VARIANTS, "domain": DOMAIN_VARIANTS,
                     "source_balanced_rank": ("quality_source_balanced_rank",),
                     "retrieval_gate": ("quality_dual_retrieval_acoustic_gate",),
                     "retrieval_confidence": ("quality_retrieval_confidence",)}[stage]
            if stage == "speech":
                speech_mean = speech_inputs[0][keep].nanmean()
                speech_train = (speech_inputs[0][keep] - speech_mean).nan_to_num()[:, None]
                speech_valid = (speech_inputs[1][take] - speech_mean).nan_to_num()[:, None]
            if uses_sequence:
                seq_train, seq_valid, seq_state = feature_fit(sequence_inputs, keep, take, ordinal, DEV, projection)
            if stage == "quality_followup":
                pairs = ranking_pairs(train[keep], target[keep])
                pair_targets = {"quality_caption_rank": pairs["caption_rank"],
                                "quality_cross_source_rank": pairs["cross_source_rank"]}
                source_ids = torch.as_tensor(pd.factorize(train.model_name[keep])[0], device=DEV)
            if stage == "rank_mix":
                pairs = ranking_pairs(train[keep], target[keep])
                pair_targets = {name: mix_pairs(tuple(pairs.values()), agreement)
                                for name, agreement in zip(RANK_MIX_VARIANTS, (False, True))}
            if stage == "gating":
                pairs = ranking_pairs(train[keep], target[keep])
                pair_targets = dict.fromkeys(GATE_VARIANTS, pairs["caption_rank"])
            if stage in ("rank_strength", "ordered_frames", "gate_ordered", "rank_gate", "retrieval", "domain",
                         "source_balanced_rank", "retrieval_gate", "retrieval_confidence"):
                pairs = ranking_pairs(train[keep], target[keep])
                source_codes = None
                if stage == "source_balanced_rank":
                    source_codes = torch.as_tensor(pd.factorize(train.model_name[keep])[0],device=DEV)
                mixed = mix_pairs(tuple(pairs.values()), True, source_codes)
                pair_targets = dict.fromkeys(names, mixed)
            variants = tuple((name,ordinal,interaction,.03,crossed) for name in names)
        else:
            mean = ordinal.sum(1, keepdim=True)
            rank = training_target(ordinal, train.average_score[keep].to_numpy())
            rbf = fit_recipe(a, True)
            variants = (("mean",mean,None,0.,row), ("rank_cdf",rank,None,0.,row),
                        ("interaction",ordinal,interaction,.03,row), ("rank_interaction",rank,interaction,.03,row),
                        ("summary_rbf",ordinal,rbf,.03,row))
        for name, y, recipe, weight, parameters in variants:
            branch_weights = [*weights[:4],*tuned_views[name][:3]] if tuned_views else weights
            tr, va, w = attach_extra(a,b,branch_weights,recipe,weight)
            if uses_quality:
                q_recipe = {} if name == "quality_additive" else quality_recipe
                tr = [*tr, *quality_features(a, quality_train, q_recipe)]
                va = [*va, *quality_features(b, quality_valid, q_recipe)]
                w = [*w, .03, *([.03] if q_recipe else [])]
            if uses_sequence:
                tr, va, w = [*tr, seq_train], [*va, seq_valid], [*w, .03]
            if stage == "speech":
                tr, va, w = [*tr, speech_train], [*va, speech_valid], [*w, .01]
            if stage == "domain":
                from alignment_domain_features import fit_domain_features

                da,db,domain=fit_domain_features(a,b,ordinal,train.model_name[keep].to_numpy(),
                                                 name=="quality_latent_grl")
                tr,va,w=[*tr,da],[*va,db],[*w,.01]
            if uses_gate:
                ga = gated_features(a, quality_train, train.text[keep], recipe, q_recipe, name)
                gb = gated_features(b, quality_valid, valid.text[take], recipe, q_recipe, name)
                tr, va, w = [*tr, ga], [*va, gb], [*w, .03]
            if stage in ("retrieval", "retrieval_gate", "retrieval_confidence"):
                count=1 if name=="quality_caption_retrieval" else 2
                matches=[banks[i].copy() for i in range(count)]
                for i,bank in enumerate(matches):
                    ra,rb=retrieval[0][i][keep],retrieval[1][i][take]
                    if stage=="retrieval_confidence":
                        confidence=retrieval_reliability(ra)
                        bank["confidence"]=confidence
                        ra,rb=apply_reliability(ra,confidence),apply_reliability(rb,confidence)
                    tr.append(ra)
                    va.append(rb)
                    w.append(.03)
            if uses_order:
                width = 2 if name == "quality_order_coverage" else 5
                order_train = order_inputs[0][0][keep, :width]
                order_valid = order_inputs[1][0][take, :width]
                tr, va, w = [*tr, order_train], [*va, order_valid], [*w, .01]
            pred, head, _ = fit(tr, va, w, y, parameters, y is ordinal,
                                pair_targets=pair_targets.get(name),
                                group_ids=source_ids if name == "quality_group_dro" else None,
                                pair_strength=pair_strength)
            frame.loc[take,name+suffix] = pred
            srcc = spearmanr(valid.average_score[take],pred).statistic
            print(fold,name,round(srcc,6),flush=True)
            if fold == "all":
                assert np.max(np.abs(pred-predict_head(head,va))) < .01001
                head.update(attention=attention, extra_recipe=recipe if weight else None)
                if uses_quality:
                    head["quality_recipe"] = q_recipe
                if uses_sequence:
                    head["frame_attention"] = seq_state
                if stage == "speech":
                    head["speech_mean"] = speech_mean
                if uses_gate:
                    head["gate_name"] = name
                if uses_order:
                    head["ordered_width"] = width
                if stage in ("retrieval", "retrieval_gate", "retrieval_confidence"):
                    head["retrieval_banks"] = matches
                if stage == "domain":
                    head["domain_latent"] = domain
                head.update({name:torch.from_numpy(v) for name,v in
                             zip(("audio_mean","window_mean","text_mean"),means)})
                torch.save(head,destination/(name+".pt"))
        frame.to_csv(destination/"predictions.csv",index=False)
    if selected:
        pd.DataFrame(selected).to_csv(destination/"selected.csv",index=False)
    if stage == "gate_no_rank":
        return
    systems = {"initial":SYSTEMS,"refine":REFINED,"kernel":KERNEL_VARIANTS,"branch":BRANCH_VARIANTS,
               "multiview":MULTIVIEW_VARIANTS,"pair_rank":PAIR_VARIANTS,"quality":QUALITY_VARIANTS,
               "quality_followup":QUALITY_FOLLOWUP,"sequence":("quality_frame_attention",),
               "speech":("quality_whisper",),"rank_mix":RANK_MIX_VARIANTS,
               "tacos_transfer":("quality_tacos_attention",),"gating":GATE_VARIANTS,
               "rank_strength":("quality_tuned_rank_strength",),"ordered_frames":ORDER_VARIANTS,
               "gate_ordered":(GATE_ORDERED,),
               "rank_gate":("quality_agreement_acoustic_gate",),"retrieval":RETRIEVAL_VARIANTS,
               "domain":DOMAIN_VARIANTS,"source_balanced_rank":("quality_source_balanced_rank",),
               "retrieval_gate":("quality_dual_retrieval_acoustic_gate",),
               "retrieval_confidence":("quality_retrieval_confidence",)}[stage]
    summarize(frame, systems, destination, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine",action="store_const",const="refine",dest="stage")
    mode.add_argument("--kernel-grid",action="store_const",const="kernel",dest="stage")
    mode.add_argument("--followup","--laion-rbf",action="store_const",const="branch",dest="stage")
    mode.add_argument("--multiview",action="store_const",const="multiview",dest="stage")
    mode.add_argument("--pair-rank",action="store_const",const="pair_rank",dest="stage")
    mode.add_argument("--audiobox",action="store_const",const="quality",dest="stage")
    mode.add_argument("--quality-followup",action="store_const",const="quality_followup",dest="stage")
    mode.add_argument("--frame-attention",action="store_const",const="sequence",dest="stage")
    mode.add_argument("--whisper-speech",action="store_const",const="speech",dest="stage")
    mode.add_argument("--rank-mix",action="store_const",const="rank_mix",dest="stage")
    mode.add_argument("--tacos-attention",action="store_const",const="tacos_transfer",dest="stage")
    mode.add_argument("--gated-features",action="store_const",const="gating",dest="stage")
    mode.add_argument("--rank-strength",action="store_const",const="rank_strength",dest="stage")
    mode.add_argument("--ordered-frames",action="store_const",const="ordered_frames",dest="stage")
    mode.add_argument("--gate-ordered",action="store_const",const="gate_ordered",dest="stage")
    mode.add_argument("--gate-no-rank",action="store_const",const="gate_no_rank",dest="stage")
    mode.add_argument("--rank-gate",action="store_const",const="rank_gate",dest="stage")
    mode.add_argument("--caption-retrieval",action="store_const",const="retrieval",dest="stage")
    mode.add_argument("--domain-adversary",action="store_const",const="domain",dest="stage")
    mode.add_argument("--source-balanced-rank",action="store_const",const="source_balanced_rank",dest="stage")
    mode.add_argument("--retrieval-gate",action="store_const",const="retrieval_gate",dest="stage")
    mode.add_argument("--retrieval-confidence",action="store_const",const="retrieval_confidence",dest="stage")
    run(parser.parse_args().stage or "initial")
