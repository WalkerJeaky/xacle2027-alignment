"""Fit the three submitted scoring heads at the published full-data settings."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from alignment_ridge import META, RESULTS
from audio_caption_retrieval import audio_caption_bank, retrieved_scores
from check_finelap_generalization import read_data
from check_laion_srcc import BASE, DEV
from check_optimization_sprint import (
    DEST, attach_extra, cached_parts, fit_recipe, fold_features, gated_features,
    mix_pairs, quality_features, quality_parameters, ranking_pairs,
    survival_targets, train_attention,
)
from check_preference_location import pool
from check_three_routes import fit, score_batch
from experiment import evaluate_all
from extract_audiobox import read_scores
from finelap_ordered_features import ordered_features, read_test_scores
from match_features import with_products
from relate_supervision import auxiliary_scores, calibrated_targets

MODELS = {
    "AcGate": "quality_agreement_acoustic_gate",
    "AcGate-R": "quality_dual_retrieval_acoustic_gate",
    "FrameOrd": "quality_ordered_frames",
}
BASE_WEIGHTS = (1., 1., .03, .03, .30, .03, .10)
KERNEL = SimpleNamespace(gamma=3., reg=4.)


def append_blocks(blocks, training, query, weight):
    x, z, weights = blocks
    return [*x, *training], [*z, *query], [*weights, *([weight] * len(training))]


@torch.no_grad()
def train(output):
    frames, whole, windows, maps, branches = read_data(False)
    training, validation = frames
    target = torch.from_numpy(survival_targets(training)).to(DEV)
    keep = np.ones(len(training), dtype=bool)
    calibrated = calibrated_targets(auxiliary_scores(DEST, training), training, target, keep)
    pairs = mix_pairs(tuple(ranking_pairs(training, target).values()), True)
    lookup = cached_parts([*training.text, *validation.text], DEV)
    unique = ~training.text.duplicated().to_numpy()
    means = (whole[0][:, :768].mean(0).cpu().numpy(),
             windows[0].mean((0, 1), dtype=np.float64).astype(np.float32),
             whole[0][unique, 768:1536].mean(0).cpu().numpy())
    a, b = [fold_features(f, [x], w, lookup, means, DEV)
            for f, x, w in zip(frames, whole, windows)]
    with torch.enable_grad():
        af, bf, attention = train_attention(maps[0], maps[1], target, False, DEV)
    a.extend([af, *branches[0]])
    b.extend([bf, *branches[1]])
    recipe = fit_recipe(a, False)
    qa, qb = [read_scores(split, frame, DEV)
              for split, frame in zip(("train", "validation"), frames)]
    quality_recipe = quality_parameters(a, qa)
    shared = append_blocks(attach_extra(a, b, BASE_WEIGHTS, recipe, .03),
                           quality_features(a, qa, quality_recipe),
                           quality_features(b, qb, quality_recipe), .03)
    gate = MODELS["AcGate"]
    gated = append_blocks(shared,
                          [gated_features(a, qa, training.text, recipe, quality_recipe, gate)],
                          [gated_features(b, qb, validation.text, recipe, quality_recipe, gate)], .03)
    banks = [audio_caption_bank(x, training, i) for x, i in ((whole[0], 0), (branches[0][0], 5))]
    retrieved = [[retrieved_scores(x, frame.text, bank) for x, bank in zip((g, v[0]), banks)]
                 for frame, g, v in zip(frames, whole, branches)]
    with_retrieval = append_blocks(gated, *retrieved, .03)
    comparisons = ((gated, {"gate_name": gate}),
                   (with_retrieval, {"gate_name": MODELS["AcGate-R"], "retrieval_banks": banks}))
    common = dict(attention=attention, extra_recipe=recipe, quality_recipe=quality_recipe)
    common.update({key: torch.from_numpy(value) for key, value in
                   zip(("audio_mean", "window_mean", "text_mean"), means)})
    order, order_valid = ordered_features(frames, DEV)
    ordered = append_blocks(shared, [order[0]], [order_valid[0]], .01)
    options = (*comparisons, (ordered, {"ordered_width": 5}))
    for (label, name), ((x, z, weights), state) in zip(MODELS.items(), options):
        pred, head, _ = fit(x, z, weights, calibrated, KERNEL, True, pair_targets=pairs)
        head.update(common, **state)
        torch.save(head, output / f"{name}.pt")
        metrics = evaluate_all(pred, validation.average_score)
        print(label, "validation SRCC", metrics["SRCC"], flush=True)


def load_cache(path, frame):
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["names"], frame.wav_file_name)
        return dict(cache)


@torch.no_grad()
def evaluate(output):
    frame = pd.read_csv(META / "test_average.csv")
    cache = load_cache(RESULTS / "full_test_comparison/m2d.npz", frame)
    whole = torch.from_numpy(with_products(cache["features"])).to(DEV)
    windows = cache["windows"]
    lookup = dict(zip(cache["parts"], cache["embeddings"]))
    maps = torch.from_numpy(cache["maps"]).to(DEV)
    feature_files = ("laion_clap/test.npz", "external_ablation/pe_test.npz", "finelap/test.npz")
    laion, pe, fine = [load_cache(RESULTS / path, frame)["features"] for path in feature_files]
    external = [torch.from_numpy(x).to(DEV) for x in (with_products(laion), pe, fine)]
    quality = read_scores("test", frame, DEV)
    order = read_test_scores(frame, DEV)
    captions = frame.text.tolist()
    for label, name in MODELS.items():
        head = torch.load(output / f"{name}.pt", map_location=DEV, weights_only=True)
        means = [head[key].cpu().numpy() for key in ("audio_mean", "window_mean", "text_mean")]
        features = [pool(maps, head["attention"], False), *external]
        rows = [slice(i, i + 64) for i in range(0, len(frame), 64)]
        pred = np.concatenate([
            score_batch(name, head, None, captions[row], whole[row], windows[row], lookup,
                        means, [x[row] for x in features], quality=quality[row],
                        ordered=order[row] if "ordered_width" in head else None) for row in rows
        ])
        pd.DataFrame({"wav_file_name": frame.wav_file_name, "pred_score": pred}).to_csv(
            output / f"{label}-development-test.csv", index=False)
        print(label, evaluate_all(pred, frame.average_score), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, default=RESULTS / "submitted_systems")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (RESULTS / "phrase_centering").mkdir(parents=True, exist_ok=True)
    os.chdir(BASE)
    os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
    {"train": train, "evaluate": evaluate}[args.stage](output)
