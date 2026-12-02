"""Extract shared audio features for repeatable full development-split comparisons."""
import os

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from alignment_ridge import META, RESULTS
from check_external_srcc import human_features
from check_laion_srcc import cache as laion_features
from check_preference_location import parts_for, time_regions
from check_three_routes import add_middle_parts
from check_window_context import order_scores, regions
from check_phrase_centering import encode_parts
from event_coverage import phrase_features
from experiment import BASE, XACLEBaselineModel, joint_features, load_config
from extract_audioverse import encode_manifest as encode_audioverse
from temporal_alignment import local_features
from temporal_audio import encode_windows
from datasets.xacle_baseline_dataset import get_infdataset

OUT = RESULTS / "full_test_comparison"


def save_cache(path, **arrays):
    temporary = path.with_suffix(".partial.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


@torch.inference_mode()
def extract_m2d(frame, manifest, wavs, path):
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    data = get_infdataset(manifest, wavs, cfg["max_len"], cfg["m2d_clap"]["sample_rate"])
    np.testing.assert_array_equal(frame.wav_file_name, data.df.wav_file_name)
    np.testing.assert_array_equal(frame.text, data.df.text)
    captions = frame.text.tolist()
    lookup = encode_parts(model, captions)
    add_middle_parts(model, captions, lookup)
    phrases = [parts_for(caption) for caption in captions]
    missing = list(dict.fromkeys(part for row in phrases for part in row if part not in lookup))
    for start in range(0, len(missing), 32):
        texts = missing[start:start+32]
        encoded = normalize(model.encoder.encode_text(texts).float()).cpu().numpy()
        lookup.update(zip(texts, encoded))
    maps = np.full((len(frame), max(map(len, phrases)), 12), np.nan, np.float32)
    features, windows, clauses, marks, contextual, context_order = [], [], [], [], [], []
    offset = 0
    for batch in DataLoader(data, batch_size=8, collate_fn=data.collate_fn):
        waves = batch["wavs"].to(cfg["device"])
        texts = batch["captions"]
        full = joint_features(model, waves, texts).cpu().numpy()
        window, clause, marked = encode_windows(model, waves, texts)
        context, whole = regions(model, waves)
        np.testing.assert_array_less(.9999, np.sum(full[:, :768] * whole.cpu().numpy(), axis=1))
        ctx_clause, ctx_marked = order_scores(model, context, texts)
        ctx_window = context.cpu().numpy()
        context_order.append(local_features(ctx_window, full[:, 768:], ctx_clause.cpu().numpy(),
                                            ctx_marked.cpu().numpy())[2])
        features.append(full)
        windows.append(window.cpu().numpy())
        clauses.append(clause.cpu().numpy())
        marks.append(marked.cpu().numpy())
        contextual.append(ctx_window)
        for i, region in enumerate(time_regions(model, waves).cpu().numpy(), offset):
            parts = phrases[i]
            maps[i, :len(parts)] = np.stack([lookup[p] for p in parts]) @ region.T
        offset += len(full)
        if offset % 256 == 0 or offset == len(frame):
            print("M2D", offset, len(frame), flush=True)
    full, window, ctx_window = map(np.concatenate, (features, windows, contextual))
    events = phrase_features(model, captions, full[:, :768], window)
    ctx_events = phrase_features(model, captions, full[:, :768], ctx_window)
    assert offset == len(frame) and np.isfinite(maps[:, 0]).all()
    save_cache(path, names=frame.wav_file_name.to_numpy(dtype=str), captions=frame.text.to_numpy(dtype=str),
               features=full, windows=window, clauses=np.concatenate(clauses), marks=np.concatenate(marks),
               maps=maps, events=events, contextual_order=np.concatenate(context_order), contextual_events=ctx_events,
               parts=np.array(list(lookup)), embeddings=np.stack(list(lookup.values())))


def extract_test_features():
    OUT.mkdir(exist_ok=True)
    manifest = META/"test_average.csv"
    frame = pd.read_csv(manifest, usecols=["wav_file_name", "text"])
    assert len(frame) == 3000 and frame.wav_file_name.is_unique
    wavs = META.parent/"wav/test"
    manifest = OUT/"manifest.csv"
    frame.to_csv(manifest, index=False)
    m2d = OUT/"m2d.npz"
    if not m2d.is_file():
        extract_m2d(frame, manifest, wavs, m2d)
    print("LAION-CLAP", flush=True)
    laion_features("test", frame, wavs)
    print("Human-CLAP", flush=True)
    human_features(frame, "test")
    audioverse = RESULTS/"audioverse/test.npz"
    if not audioverse.is_file():
        print("AudioVerse", flush=True)
        encoded = encode_audioverse(frame, wavs, audioverse.parent/"chunks_test")
        save_cache(audioverse, names=frame.wav_file_name.to_numpy(dtype=str),
                   captions=frame.text.to_numpy(dtype=str), features=encoded)
    print("Feature extraction completed", flush=True)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2")
    extract_test_features()
