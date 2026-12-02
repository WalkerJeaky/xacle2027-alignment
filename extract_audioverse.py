"""Extract frozen CLAP-AudioVerse embeddings using the published preprocessing."""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
DEST = ROOT/"results/audioverse"
CHECKPOINT = DEST/"checkpoint"
DATA = ROOT/"baseline/datasets/XACLE_Challenge_2027_development_dataset"
EVAL = ROOT/"XACLE2027_evaluation_dataset"


def preprocess_text(text):
    text = re.sub(r"\s([,.!?;:\"](?:\s|$))", r"\1", text.lower()).replace("  "," ")
    return re.sub(r'[(),.!?;:|*"]'," ",text)


def load_model(device):
    # The pinned model uses absolute imports for its local siblings.
    sys.path.insert(0,str(CHECKPOINT))
    try:
        from configuration_clap_audioverse import ClapAudioverseConfig
        from modeling_clap_audioverse import ClapAudioverseModel
    finally:
        sys.path.pop(0)
    config = ClapAudioverseConfig.from_pretrained(CHECKPOINT,local_files_only=True)
    config._name_or_path = str(CHECKPOINT)
    model = ClapAudioverseModel(config)
    state = load_file(CHECKPOINT/"model.safetensors")
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()


def read_wave(path, sampling_rate, seconds):
    audio,source_rate = sf.read(path,dtype="float32",always_2d=True)
    audio = audio.mean(axis=1)
    if source_rate!=sampling_rate:
        audio = soxr.resample(audio,source_rate,sampling_rate,quality="HQ")
    limit = int(seconds*sampling_rate)
    if len(audio)>limit:
        start = (len(audio)-limit)//2
        audio = audio[start:start+limit]
    return audio


@torch.inference_mode()
def encode_manifest(frame,directory,chunk_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    text = {}
    captions = frame.text.unique()
    for start in range(0,len(captions),32):
        batch = captions[start:start+32]
        encoded = model.encode_text([preprocess_text(s) for s in batch]).cpu().numpy()
        text.update(zip(batch,encoded))
    chunk_dir.mkdir(exist_ok=True,parents=True)
    chunks = []
    sr, seconds = model.config.sr,model.config.audio_max_length
    width = model.config.embed_size
    for start in range(0,len(frame),64):
        batch = frame.iloc[start:start+64]
        names = batch.wav_file_name.to_numpy(dtype=str)
        texts = batch.text.to_numpy(dtype=str)
        dest = chunk_dir/f"{start:05d}.npz"
        if dest.exists():
            with np.load(dest) as saved:
                if (np.array_equal(saved["names"],names) and np.array_equal(saved["captions"],texts)
                        and saved["features"].shape==(len(batch),2*width)
                        and np.isfinite(saved["features"]).all()):
                    chunks.append(saved["features"])
                    continue
        waves = [read_wave(directory/n,sr,seconds) for n in names]
        groups = defaultdict(list)
        for i,wav in enumerate(waves):
            if len(wav)<=model.config.n_fft//2:
                raise ValueError(f"Audio is too short for reflect padding: {names[i]}")
            groups[len(wav)].append(i)
        audio = np.empty((len(batch),width),np.float32)
        for indices in groups.values():
            for at in range(0,len(indices),8):
                take = indices[at:at+8]
                wavs = torch.from_numpy(np.stack([waves[i] for i in take])).to(device)
                audio[take] = model.encode_audio(wavs).cpu().numpy()
        if not start:
            import librosa
            reference,_ = librosa.load(directory/names[0],sr=sr,mono=True)
            if len(reference)>sr*seconds:
                offset = (len(reference)-sr*seconds)//2
                reference = reference[offset:offset+sr*seconds]
            np.testing.assert_allclose(waves[0],reference,atol=1e-5)
            first = model.encode_audio(torch.from_numpy(reference[None]).to(device)).cpu().numpy()
            np.testing.assert_allclose(audio[:1],first,rtol=.001,atol=1e-5)
        features = np.column_stack((audio,np.stack([text[s] for s in texts])))
        assert np.isfinite(features).all()
        np.testing.assert_allclose(np.linalg.norm(audio,axis=1),1.,atol=1e-5)
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp,names=names,captions=texts,features=features)
        tmp.replace(dest)
        chunks.append(features)
        if start%512==0 or start+len(batch)==len(frame):
            print(f"AudioVerse {start+len(batch)}/{len(frame)} on {device}",flush=True)
    return np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["train","validation","evaluation"])
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    folder = EVAL if args.split=="evaluation" else DATA
    manifest = "evaluation.csv" if args.split=="evaluation" else f"{args.split}_average.csv"
    frame = pd.read_csv(folder/"meta_data"/manifest)
    if args.limit:
        frame = frame.head(args.limit)
    cache = DEST/(f"smoke_{args.split}" if args.limit else f"chunks_{args.split}")
    features = encode_manifest(frame,folder/"wav"/args.split,cache)
    if not args.limit:
        tmp = DEST/f"{args.split}.partial.npz"
        np.savez(tmp,names=frame.wav_file_name.to_numpy(dtype=str),
                 captions=frame.text.to_numpy(dtype=str),features=features)
        tmp.replace(DEST/f"{args.split}.npz")


if __name__=="__main__":
    main()
