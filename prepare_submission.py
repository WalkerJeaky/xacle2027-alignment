"""Prepare model snapshots and local feature caches for the three submitted systems."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASE = ROOT / "baseline"
DATA = BASE / "datasets/XACLE_Challenge_2027_development_dataset"
EVALUATION = ROOT / "XACLE2027_evaluation_dataset"
SPLITS = ("train", "validation", "test", "evaluation")

SNAPSHOTS = (
    ("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a", "laion_clap/checkpoint"),
    ("facebook/pe-a-frame-small", "e5fc71c1f0be50279f52f292390b589780079e13", "external_ablation/pe"),
    ("AndreasXi/FineLAP", "b419aa22947d29907a5567f21b81bf3b39a40449", "finelap/checkpoint"),
    ("facebook/audiobox-aesthetics", "9b1dd8e5df9af7216e836a98974fe3b82c56ded6", "audiobox/checkpoint"),
)


def assets():
    from huggingface_hub import snapshot_download

    config = BASE / "chkpt/trained_baseline_model/config.json"
    if not (BASE / "models/xacle_baseline_model.py").exists():
        raise SystemExit("Clone or extract the official XACLE baseline into baseline/ first.")
    config.parent.mkdir(parents=True, exist_ok=True)
    copyfile(ROOT / "configs/baseline.json", config)
    for repo, revision, directory in SNAPSHOTS:
        patterns = ["*.json", "*.py", "*.txt", "*.safetensors"]
        if repo.startswith("laion/"):
            patterns.append("pytorch_model.bin")
        snapshot_download(repo, revision=revision, local_dir=RESULTS / directory,
                          allow_patterns=patterns)
    snapshot_download("FacebookAI/roberta-base", local_dir=RESULTS / "finelap/roberta",
                      allow_patterns=["config.json", "merges.txt", "vocab.json", "tokenizer*.json"])


def inputs(split):
    data = EVALUATION if split == "evaluation" else DATA
    manifest = data / "meta_data" / ("evaluation.csv" if split == "evaluation" else f"{split}_average.csv")
    return pd.read_csv(manifest), manifest, data / "wav" / split


def captions(splits):
    from check_preference_location import parts_for

    path = RESULTS / "external_ablation/caption_parts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    for split in splits:
        frame, _, _ = inputs(split)
        parts.update({caption: parts_for(caption) for caption in frame.text.unique()})
    path.write_text(json.dumps(parts, ensure_ascii=False), encoding="utf8")


def m2d(splits):
    from extract_comparison_test import extract_m2d, save_cache
    from check_laion_srcc import cache
    from check_preference_location import FOLDER as attention_dir
    from fit_event_coverage import OUT as event_dir, TEMPORAL as temporal_dir

    os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
    for directory in (attention_dir, event_dir, temporal_dir,
                      RESULTS / "m2d_clap_features", RESULTS / "laion_clap"):
        directory.mkdir(parents=True, exist_ok=True)
    for split in splits:
        frame, manifest, wavs = inputs(split)
        path = (RESULTS / "full_test_comparison/m2d.npz" if split == "test"
                else RESULTS / f"m2d_clap_features/{split}-all.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            extract_m2d(frame, manifest, wavs, path)
        if split != "test":
            names = frame.wav_file_name.to_numpy(dtype=str)
            with np.load(path) as f:
                np.testing.assert_array_equal(f["names"], names)
                save_cache(RESULTS / f"m2d_clap_features/{split}.npz", names=names, features=f["features"])
                save_cache(temporal_dir / f"{split}.npz", names=names, audio=f["windows"],
                           clause=f["clauses"], marked=f["marks"])
                save_cache(event_dir / f"{split}.npz", names=names, features=f["events"])
                save_cache(attention_dir / f"{split}_maps.npz", names=names, maps=f["maps"])
        cache(split, frame, wavs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("assets", "captions", "m2d"))
    parser.add_argument("splits", nargs="*", metavar="SPLIT")
    args = parser.parse_args()
    valid = SPLITS if args.stage == "captions" else SPLITS[:3]
    if any(split not in valid for split in args.splits):
        parser.error(f"{args.stage} expects splits from {', '.join(valid)}")
    if args.stage == "assets":
        if args.splits:
            parser.error("assets does not take a split")
        assets()
    else:
        stages = {"captions": captions, "m2d": m2d}
        stages[args.stage](args.splits or SPLITS[:3])
