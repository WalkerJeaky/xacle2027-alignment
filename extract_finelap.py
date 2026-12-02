"""Extract frozen FineLAP clip and phrase features from the XACLE manifests."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from safetensors.torch import load_file
from transformers import RobertaConfig, RobertaModel
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results/finelap"
PARTS = ROOT / "results/external_ablation/caption_parts.json"
DATA = ROOT / "baseline/datasets/XACLE_Challenge_2027_development_dataset"
EVAL = ROOT / "XACLE2027_evaluation_dataset"


def load_model(device):
    # The pinned checkpoint contains the complete fine-tuned RoBERTa weights.
    # Only the original tokenizer files and architecture config are needed separately.
    sys.path.insert(0, str(DEST))
    from checkpoint.configuration_finelap import FineLAPConfig
    from checkpoint.modeling_finelap import FineLAPModel

    cfg = FineLAPConfig.from_pretrained(DEST / "checkpoint", local_files_only=True)
    cfg.text_encoder_name = str(DEST / "roberta")
    with patch.object(RobertaModel, "from_pretrained",
                      side_effect=lambda path, **kw: RobertaModel(RobertaConfig.from_pretrained(path), **kw)):
        model = FineLAPModel(cfg)
    model.load_state_dict(load_file(DEST / "checkpoint/model.safetensors"), strict=True)
    return model.to(device).eval()


def extract_audio(model, paths):
    encoded = model.encode_audio(paths)
    clip = F.normalize(model.global_audio_proj(encoded[:, 0]), dim=-1)
    dense = F.normalize(model.local_audio_proj(encoded[:, 1:]), dim=-1)
    return clip, dense


def summarize(clip, dense, text):
    global_scores = (text @ clip).cpu().numpy()
    scores = (text @ dense.T).cpu().numpy()
    n = max(1, int(np.ceil(scores.shape[1] * .05)))
    peaks = np.partition(scores, -n, axis=1)[:, -n:].mean(axis=1)
    positions = scores[1:].argmax(axis=1) / max(1, scores.shape[1]-1)
    return [global_scores[0], global_scores[1:].min(), global_scores[1:].mean(),
            scores[0].mean(), peaks[0], peaks[1:].min(), peaks[1:].mean(),
            (peaks[1:]-scores[1:].mean(axis=1)).mean(), positions[-1]-positions[0]]


@torch.inference_mode()
def extract(split, limit, frame_embeddings=False):
    folder = EVAL if split == "evaluation" else DATA
    meta = "evaluation.csv" if split == "evaluation" else split+"_average.csv"
    frame = pd.read_csv(folder / "meta_data" / meta,usecols=["wav_file_name","text"])
    if limit:
        frame = frame.iloc[:limit]
    parts = json.loads(PARTS.read_text(encoding="utf8"))
    phrases = {caption: [caption, *parts[caption]] for caption in frame.text.unique()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    lookup = {}
    unique = list(dict.fromkeys(p for row in phrases.values() for p in row))
    for start in range(0, len(unique), 32):
        batch = unique[start:start+32]
        lookup.update(zip(batch, model.get_global_text_embeds(batch).cpu()))
    paths = folder / "wav" / split
    first = str(paths / frame.wav_file_name.iloc[0])
    clip, dense = extract_audio(model, [first])
    torch.testing.assert_close(clip, model.get_global_audio_embeds([first]))
    torch.testing.assert_close(dense, model.get_dense_audio_embeds([first]))
    print(split, device, len(frame), flush=True)
    tag = "_frames" if frame_embeddings else ""
    cache = DEST / ((f"chunks_{split}" if limit is None else f"smoke_{split}") + tag)
    cache.mkdir(exist_ok=True)
    files = []
    for start in range(0, len(frame), 16):
        batch = frame.iloc[start:start+16]
        names = batch.wav_file_name.to_numpy(dtype=str)
        captions = batch.text.to_numpy(dtype=str)
        dest = cache / f"{start:05d}.npz"
        files.append(dest)
        if dest.exists():
            with np.load(dest) as saved:
                if (np.array_equal(saved["names"], names) and np.array_equal(saved["captions"], captions)
                        and saved["features"].shape == (len(names),9) and np.isfinite(saved["features"]).all()):
                    if not frame_embeddings or (saved["frames"].ndim == 3 and saved["frame_counts"].shape == (len(names),)):
                        continue
        features, frame_vectors, frame_counts = [], [], []
        for offset in range(0, len(names), 4):
            wavs = [str(paths / name) for name in names[offset:offset+4]]
            clip, dense = extract_audio(model, wavs)
            for j, path in enumerate(wavs):
                caption = captions[offset+j]
                text = torch.stack([lookup[p] for p in phrases[caption]]).to(device)
                # Dense tokens each cover sixteen 10 ms mel steps. Exclude wholly padded tokens.
                audio = sf.info(path)
                valid = min(64, max(1, (audio.frames-400)//160//16+1))
                assert audio.samplerate == 16000 and dense.shape[1] == 64
                features.append(summarize(clip[j], dense[j, :valid], text))
                if frame_embeddings:
                    frame_vectors.append(dense[j].cpu().numpy().astype(np.float16))
                    frame_counts.append(valid)
        features = np.asarray(features, dtype=np.float32)
        assert features.shape == (len(names),9) and np.isfinite(features).all()
        tmp = dest.with_suffix(".partial.npz")
        values = dict(names=names, captions=captions, features=features)
        if frame_embeddings:
            values.update(frames=np.asarray(frame_vectors), frame_counts=np.asarray(frame_counts, dtype=np.uint8))
        np.savez(tmp, **values)
        tmp.replace(dest)
        if start % 256 == 0 or start+len(batch) == len(frame):
            print(split, start+len(batch), flush=True)
    if frame_embeddings:
        cache_fields = ("names", "captions", "frames", "frame_counts")
        chunks = {key: [] for key in cache_fields}
        for file in files:
            with np.load(file) as saved:
                for key in cache_fields:
                    chunks[key].append(saved[key])
        tmp = cache / "complete.partial.npz"
        assembled = {key: np.concatenate(values) for key, values in chunks.items()}
        np.testing.assert_array_equal(assembled["names"], frame.wav_file_name)
        np.savez(tmp, **assembled, phrase_names=np.asarray(unique, dtype=str),
                 phrase_embeddings=torch.stack([lookup[p] for p in unique]).numpy().astype(np.float16))
        tmp.replace(DEST / (f"{split}_frames.npz" if limit is None else f"{split}_frames_smoke.npz"))
    elif limit is None:
        chunks = []
        for file in files:
            with np.load(file) as saved:
                chunks.append(saved["features"])
        tmp = DEST / f"{split}.partial.npz"
        np.savez(tmp, names=frame.wav_file_name.to_numpy(dtype=str),
                 captions=frame.text.to_numpy(dtype=str), features=np.concatenate(chunks))
        tmp.replace(DEST / f"{split}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "validation", "test", "evaluation"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--frame-embeddings", action="store_true")
    args = parser.parse_args()
    extract(args.split, args.limit, args.frame_embeddings)
