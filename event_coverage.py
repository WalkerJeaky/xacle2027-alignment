"""Compare the best and worst supported phrases of unordered captions."""
import os
import re

import numpy as np
import torch
from torch.nn.functional import normalize

from alignment_ridge import RESULTS, load_split
from experiment import BASE, XACLEBaselineModel, load_config
from temporal_audio import OUT as TEMPORAL, clauses

OUT = RESULTS / "event_coverage"
SEPARATOR = re.compile(r",|\b(?:as well as|along with|and|while|as(?! if\b)|with)\b", re.I)


def phrases(caption):
    if clauses(caption):
        return ()
    parts = [p.strip(" .,'") for p in SEPARATOR.split(caption)]
    parts = tuple(p for p in parts if len(p.split()) >= 2)
    return parts if len(parts) >= 2 else ()


def phrase_features(model, captions, audio, windows):
    parts = [phrases(c) for c in captions]
    unique = list(dict.fromkeys(p for row in parts for p in row))
    lookup = {}
    for i in range(0, len(unique), 32):
        batch = unique[i:i + 32]
        embeddings = normalize(model.encoder.encode_text(batch).float()).cpu().numpy()
        lookup.update(zip(batch, embeddings))
    out = np.zeros((len(parts), 5), np.float32)
    for i, row in enumerate(parts):
        if row:
            embeds = np.stack([lookup[p] for p in row])
            full = embeds @ audio[i]
            best_window = (embeds @ windows[i].T).max(axis=1)
            out[i] = [1, full.max(), best_window.max(), full.min(), best_window.min()]
    return out


@torch.inference_mode()
def main():
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE / "hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        frame, full = load_split(split)
        with np.load(TEMPORAL / f"{split}.npz") as data:
            np.testing.assert_array_equal(data["names"], frame.wav_file_name)
            features = phrase_features(model, frame.text, full[:, :768], data["audio"])
        assert np.isfinite(features).all()
        path = OUT / f"{split}.partial.npz"
        np.savez(path, names=frame.wav_file_name.to_numpy(dtype=str), features=features)
        path.replace(OUT / f"{split}.npz")
        print(split, int(features[:, 0].sum()), "eligible recordings", flush=True)


if __name__ == "__main__":
    main()
