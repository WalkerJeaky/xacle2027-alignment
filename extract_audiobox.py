"""Cache the four Audiobox Aesthetics scores in manifest order."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from safetensors.torch import load_file

from extract_finelap import DATA, EVAL, ROOT

DEST = ROOT / "results/audiobox"


def predictor():
    sys.path.insert(0, str(DEST / "runtime"))
    from audiobox_aesthetics.infer import AXES_NAME, AesMultiOutput, AesPredictor, Normalize

    class LocalPredictor(AesPredictor):
        def setup_model(self):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = DEST / "checkpoint"
            self.model = AesMultiOutput(**json.loads((checkpoint / "config.json").read_text()))
            self.model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
            self.model.to(self.device).eval()
            self.target_transform = {
                axis: Normalize(**self.model.target_transform[axis]) for axis in AXES_NAME
            }

    return LocalPredictor(checkpoint_pth=None), AXES_NAME


def extract(splits, batch_size, limit):
    model, axes = predictor()
    for split in splits:
        folder = EVAL if split == "evaluation" else DATA
        meta = "evaluation.csv" if split == "evaluation" else split + "_average.csv"
        table = pd.read_csv(folder / "meta_data" / meta, usecols=["wav_file_name"])
        names = table.wav_file_name.to_numpy(dtype=str)[:limit]
        wavdir = folder / "wav" / split
        chunk_dir = DEST / (f"chunks_{split}" if limit is None else f"smoke_{split}")
        chunk_dir.mkdir(exist_ok=True)
        all_features = []
        print(split, model.device, len(names), flush=True)
        for start in range(0, len(names), 128):
            chunk = names[start:start + 128]
            dest = chunk_dir / f"{start:05d}.npz"
            features = None
            if dest.exists():
                with np.load(dest) as saved:
                    values = saved["features"]
                    if (np.array_equal(saved["names"], chunk) and np.array_equal(saved["axes"], axes)
                            and values.shape == (len(chunk), len(axes)) and np.isfinite(values).all()):
                        features = values
            if features is None:
                rows = []
                for first in range(0, len(chunk), batch_size):
                    batch = []
                    for name in chunk[first:first + batch_size]:
                        wav, rate = sf.read(wavdir / name, dtype="float32", always_2d=True)
                        batch.append({"path": torch.from_numpy(wav.T), "sample_rate": rate})
                    scores = model.forward(batch)
                    rows.extend([[row[axis] for axis in axes] for row in scores])
                features = np.asarray(rows, dtype=np.float32)
                assert features.shape == (len(chunk), len(axes)) and np.isfinite(features).all()
                write_scores(dest, chunk, axes, features)
            all_features.append(features)
            print(split, start + len(chunk), flush=True)
        suffix = "" if limit is None else "_smoke"
        write_scores(DEST / f"{split}{suffix}.npz", names, axes, np.concatenate(all_features))


def read_scores(split, frame, device):
    return load_scores(DEST / f"{split}.npz", frame, device)


def load_scores(path, frame, device):
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["names"], frame.wav_file_name)
        np.testing.assert_array_equal(cache["axes"], ("CE", "CU", "PC", "PQ"))
        values = cache["features"]
    assert values.shape == (len(frame), 4) and np.isfinite(values).all()
    return torch.from_numpy(values).to(device)


def write_scores(dest, names, axes, features):
    tmp = dest.with_suffix(".partial.npz")
    np.savez(tmp, names=names, axes=axes, features=features)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=["train", "validation", "test", "evaluation"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    extract(args.splits, args.batch_size, args.limit)

