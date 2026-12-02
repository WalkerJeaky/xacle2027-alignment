"""Validate the released XACLE head and compare two losses on frozen features."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline"
sys.path.insert(0, str(BASE))

from datasets.xacle_baseline_dataset import get_dataset
from evaluate import evaluate_all
from losses.loss_function import get_loss_function
from models.xacle_baseline_model import XACLEBaselineModel
from utils.checkpoint import load_trainable_checkpoint, save_trainable_checkpoint
from utils.config import load_config
from utils.runtime import seed_everything


def ordered_pair_loss(pred, target, frequencies, beta):
    # Use one copy of each strictly ordered pair. Tied listener scores provide
    # no directional information. Match the baseline's class weighting.
    weight = (1 - beta) / (1 - beta ** frequencies.float())
    pair_weight = (weight[:, None] * weight[None, :]).sqrt() / weight.sum()
    ordered = target[:, None] > target[None, :]
    difference = pred[:, None] - pred[None, :]
    penalty = pair_weight * F.softplus(-difference)
    return penalty[ordered].sum() / ordered.sum().clamp_min(1) / 2


def joint_features(model, wavs, captions):
    audio = model.encoder.encode_audio(wavs)
    text = model.encoder.encode_text(captions)
    model._validate_embeddings(audio, text)
    return torch.cat([F.normalize(audio.float()), F.normalize(text.float())], 1)


@torch.no_grad()
def extract(model, cfg, split):
    dataset = get_dataset(cfg[split + "_list"], Path(cfg["wav_dir"]) / split,
                          cfg["max_len"], cfg["m2d_clap"]["sample_rate"])
    expected = {"train": 7500, "validation": 3000}[split]
    if len(dataset) != expected or not dataset.df.wav_file_name.is_unique:
        raise ValueError(f"Expected {expected} unique files in {split}")
    features, scores, counts = [], [], []
    for i, batch in enumerate(DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn), 1):
        feature = joint_features(model, batch["wavs"].to(cfg["device"]), batch["captions"])
        features.append(feature.cpu())
        scores.append(batch["scores"])
        counts.append(batch["num_class"])
        if i % 125 == 0:
            print(f"{split}: encoded {i * 4}/{len(dataset)}", flush=True)
    return dataset.df, tuple(torch.cat(parts) for parts in (features, scores, counts))


def write_validation(model, features, frame, folder):
    with torch.no_grad():
        prediction = model.score_predictor(model.projector(features)).cpu() * 5 + 5
    # Match the official inference CSV rounding before computing the metrics.
    rounded = [round(value, 2) for value in prediction.tolist()]
    if not np.isfinite(rounded).all() or not np.isfinite(frame.average_score).all():
        raise ValueError("Non-finite predictions or targets")
    metrics = evaluate_all(rounded, frame.average_score.tolist())
    folder.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"wav_file_name": frame.wav_file_name, "pred_score": rounded})
    predictions.to_csv(folder / "validation_predictions.csv", index=False)
    if "model_ID" in frame:
        groups = []
        for generator, rows in frame.groupby("model_ID"):
            scores = predictions.loc[rows.index, "pred_score"]
            srcc = spearmanr(rows.average_score, scores).statistic
            groups.append({"model_id": generator, "source": rows.model_name.iloc[0], "n": len(rows), "SRCC": srcc})
        pd.DataFrame(groups).to_csv(folder / "validation_by_generator.csv", index=False)
    (folder / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(folder.name, metrics, flush=True)
    return metrics


def train_head(model, train, valid, frame, cfg, mode, folder):
    seed_everything(cfg["seed"])
    projector, predictor = model.projector, model.score_predictor
    opt = torch.optim.Adam([*projector.parameters(), *predictor.parameters()],
                           lr=cfg["lr"], weight_decay=1e-5)
    official = get_loss_function(cfg["loss"])
    weights = cfg["loss"]["loss_weights"]
    best = -float("inf")
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in range(cfg["epochs"]):
        projector.train()
        for idx in torch.randperm(len(train[0])).split(cfg["batch_size"]):
            x, y, n = (part[idx] for part in train)
            pred = predictor(projector(x))
            if mode == "control":
                loss = official(pred, y, n)
            else:
                point = official.loss_instances[0](pred, y, n)
                rank = ordered_pair_loss(pred, y, n, cfg["loss"]["contrastive"]["beta"])
                loss = weights[0] * point + weights[1] * rank
            opt.zero_grad()
            loss.backward()
            opt.step()
        projector.eval()
        with torch.no_grad():
            score = spearmanr(predictor(projector(valid)).cpu().numpy(), frame.average_score).statistic
        print(f"{mode} epoch {epoch + 1}: validation SRCC {score:.4f}", flush=True)
        if np.isfinite(score) and score > best:
            best = score
            save_trainable_checkpoint(model, folder / "best_model.pt")
    if not np.isfinite(best):
        raise ValueError("No finite validation SRCC")
    load_trainable_checkpoint(model, folder / "best_model.pt")
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    write_validation(model, valid, frame, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "validate", "compare"])
    args = parser.parse_args()
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE / "hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    cfg.update(num_workers=0, inference_batch_size=4)
    if args.stage != "smoke" and not Path(cfg["validation_list"]).is_file():
        parser.error(f"Official data needed at {Path(cfg['validation_list']).resolve()}")
    seed_everything(cfg["seed"])
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    initial = [copy.deepcopy(head.state_dict()) for head in (model.projector, model.score_predictor)]
    load_trainable_checkpoint(model, "chkpt/trained_baseline_model/best_model.pt")
    if args.stage == "smoke":
        # A zero tensor checks model wiring only. It never enters an experiment.
        with torch.inference_mode():
            batch = {"wavs": torch.zeros(4, 160000, device=cfg["device"]), "captions": ["silence"] * 4}
            result = model(batch)
            assert result.shape == (4,) and torch.isfinite(result).all()
            cached = joint_features(model, batch["wavs"], batch["captions"])
            torch.testing.assert_close(model.score_predictor(model.projector(cached)), result)
        print(f"Official forward and cached head match on {cfg['device']}, batch size 4")
        if cfg["device"].startswith("cuda"):
            print(f"Peak PyTorch allocation: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        return
    frame, (valid, _, _) = extract(model, cfg, "validation")
    valid = valid.to(cfg["device"])
    metrics = write_validation(model, valid, frame, ROOT / "results" / "released")
    if args.stage == "validate":
        return
    if abs(metrics["SRCC"] - 0.5844) > 0.001:
        raise RuntimeError("Investigate the baseline reproduction before comparing losses.")
    _, train = extract(model, cfg, "train")
    del model.encoder
    train = tuple(t.to(cfg["device"]) for t in train)
    for mode in ("control", "ranking"):
        for head, state in zip((model.projector, model.score_predictor), initial):
            head.load_state_dict(state)
        train_head(model, train, valid, frame, cfg, mode, ROOT / "results" / mode)


if __name__ == "__main__":
    main()
