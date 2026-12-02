"""Four chronological 2.5 s embeddings and explicit first/last clause matches."""
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from experiment import BASE, ROOT, XACLEBaselineModel, load_config
from datasets.xacle_baseline_dataset import get_infdataset

OUT = ROOT / "results/temporal_alignment"
ORDER = re.compile(r"\b(?:and\s+then|then|followed\s+by|after\s+which|before)\b", re.I)


def clauses(caption):
    parts = ORDER.split(caption)
    start, end = parts[0].strip(" ,.;:"), parts[-1].strip(" ,.;:")
    return (start, end) if len(parts) > 1 and start and end else None


def encode_windows(model, wavs, captions):
    batch = len(captions)
    windows = wavs.reshape(batch * 4, -1)
    audio = normalize(model.encoder.encode_audio(windows).float()).reshape(batch, 4, -1)
    scores = audio.new_zeros((batch, 4, 2))
    pairs = [(i, parts) for i, caption in enumerate(captions) if (parts := clauses(caption))]
    marked = torch.zeros(batch, device=audio.device, dtype=torch.bool)
    if pairs:
        indices, phrases = zip(*pairs)
        tokens = [phrase for pair in phrases for phrase in pair]
        embeddings = normalize(model.encoder.encode_text(tokens).float()).reshape(len(pairs), 2, -1)
        idx = list(indices)
        scores[idx] = audio[idx] @ embeddings.transpose(1, 2)
        marked[idx] = True
    return audio, scores, marked


@torch.inference_mode()
def main():
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE / "hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        dataset = get_infdataset(cfg[split + "_list"], Path(cfg["wav_dir"]) / split,
                                 cfg["max_len"], cfg["m2d_clap"]["sample_rate"])
        n = len(dataset)
        audio = np.empty((n, 4, 768), np.float32)
        clause = np.empty((n, 4, 2), np.float32)
        marked = np.empty(n, bool)
        offset = 0
        for batch in DataLoader(dataset, batch_size=8, collate_fn=dataset.collate_fn):
            a, c, m = encode_windows(model, batch["wavs"].to(cfg["device"]), batch["captions"])
            take = slice(offset, offset + len(a))
            audio[take], clause[take], marked[take] = [t.cpu().numpy() for t in (a, c, m)]
            offset += len(a)
            if offset % 1000 == 0 or offset == n:
                print(split, offset, "/", n, flush=True)
        assert offset == n and np.isfinite(audio).all() and np.isfinite(clause).all()
        tmp = OUT / f"{split}.partial.npz"
        np.savez(tmp, audio=audio, clause=clause, marked=marked,
                 names=dataset.df.wav_file_name.to_numpy(dtype=str))
        tmp.replace(OUT / f"{split}.npz")


if __name__ == "__main__":
    main()
