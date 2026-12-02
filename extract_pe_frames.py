"""Extract per-caption support from PE-A-Frame at native resolution and at 12 bins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoTokenizer, PeAudioFrameLevelModel

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results/external_ablation"
DATA = ROOT / "baseline/datasets/XACLE_Challenge_2027_development_dataset"
EVAL = ROOT / "XACLE2027_evaluation_dataset"


def summarize(scores):
    # Rows are the full caption followed by its constituent sound phrases.
    count = max(1, int(np.ceil(scores.shape[1] * .05)))
    peaks = np.partition(scores, -count, axis=1)[:, -count:].mean(axis=1)
    phrases = peaks[1:]
    positions = scores[1:].argmax(axis=1) / max(1, scores.shape[1]-1)
    return [scores[0].mean(), peaks[0], phrases.min(), phrases.mean(),
            (peaks[1:]-scores[1:].mean(axis=1)).mean(), positions[-1]-positions[0]]


def chunked_embedder(layer, values, padding_mask=None):
    # Eight neighbouring codec frames exceed the receptive radius of all DAC convolutions.
    # Keeping the actual clip boundary in boundary blocks reproduces the encoder's own padding.
    hop = layer.config.dac_config.hop_length
    n = values.shape[-1] // hop
    blocks = []
    for start in range(0,n,48):
        end = min(start+48,n)
        lo,hi = max(0,start-8), min(n,end+8)
        piece = values[:,:,lo*hop:hi*hop]
        code = layer.bottleneck(layer.dac_encoder(piece))
        blocks.append(code[:,:,start-lo:end-lo])
    encoded = torch.cat(blocks,dim=2).transpose(1,2)
    return layer.data_proj(encoded), None if padding_mask is None else padding_mask[:,::hop]


@torch.inference_mode()
def extract(split, limit):
    folder = EVAL if split == "evaluation" else DATA
    meta = "evaluation.csv" if split == "evaluation" else split+"_average.csv"
    frame = pd.read_csv(folder/"meta_data"/meta,usecols=["wav_file_name","text"])
    parts = json.loads((DEST/"caption_parts.json").read_text(encoding="utf8"))
    cache = DEST/("pe_chunks_"+split)
    cache.mkdir(exist_ok=True)
    end = min(len(frame),limit) if limit else len(frame)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    model = PeAudioFrameLevelModel.from_pretrained(DEST/"pe", local_files_only=True,
        attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(DEST/"pe",local_files_only=True)
    model.text_model.to(device)
    model.text_audio_head.to(device)
    phrases = list(dict.fromkeys(p for c in frame.text.iloc[:end] for p in [c,*parts[c]]))
    lookup = {}
    for i in range(0,len(phrases),16):
        batch = phrases[i:i+16]
        tokens = tok(batch,return_tensors="pt",padding=True,truncation=True,max_length=128).to(device)
        encoded = model.text_model(**tokens).last_hidden_state[:,0]
        lookup.update(zip(batch,model.text_audio_head(encoded).float().cpu()))
    del model.text_model,model.text_audio_head
    model.to(device)
    if device=="cuda":
        from types import MethodType
        layer=model.audio_encoder.embedder
        probe=torch.linspace(-.35,.35,1920*64,device=device).cos()[None,None]
        reference=layer(probe)[0]
        layer.forward=MethodType(chunked_embedder,layer)
        torch.testing.assert_close(layer(probe)[0], reference,rtol=.001,atol=.0002)
    print(split,device,end,flush=True)
    for i in range(0,end,16):
        dest = cache/f"{i:05d}.npz"
        batch = frame.iloc[i:min(i+16,end)]
        names = batch.wav_file_name.to_numpy(dtype=str)
        if dest.exists():
            with np.load(dest) as z:
                if np.array_equal(z["names"],names): continue
        fine, coarse = [], []
        for row in batch.itertuples():
            wav,sr = sf.read(folder/"wav"/split/row.wav_file_name,frames=160000,dtype="float32")
            assert sr == 16000 and wav.ndim == 1
            wav = resample_poly(wav,3,1)
            wav = np.pad(wav,(0,(-len(wav))%1920),mode="reflect")
            values = torch.as_tensor(wav,device=device,dtype=dtype)[None,None]
            emb = model.get_audio_embeds(values)[0]
            text = torch.stack([lookup[p] for p in [row.text,*parts[row.text]]]).to(device)
            scores = (text @ emb.T).float().cpu().numpy()
            assert scores.shape[1] == len(wav)//1920 and np.isfinite(scores).all()
            fine.append(summarize(scores))
            bins = np.array_split(scores,min(12,scores.shape[1]),axis=1)
            coarse.append(summarize(np.stack([b.mean(axis=1) for b in bins],axis=1)))
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp,names=names,features=np.array(fine,np.float32),coarse=np.array(coarse,np.float32))
        tmp.replace(dest)
        if i%256==0: print(split,i+len(batch),flush=True)
    if end == len(frame):
        values = {key:[] for key in ("names","features","coarse")}
        for i in range(0,end,16):
            with np.load(cache/f"{i:05d}.npz") as z:
                for k in values: values[k].append(z[k])
        values={k:np.concatenate(v) for k,v in values.items()}
        np.testing.assert_array_equal(values["names"],frame.wav_file_name)
        np.savez(DEST/f"pe_{split}.npz",captions=frame.text.to_numpy(dtype=str),**values)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["train","validation","test","evaluation"])
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    extract(args.split,args.limit)
