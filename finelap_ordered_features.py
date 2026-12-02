"""Extract ordered FineLAP paths with the same cosine scoring used on CompA-Order."""
import argparse

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from check_compa_order import order_parts
from extract_finelap import DATA, DEST, EVAL, ROOT, extract_audio, load_model

OUT = ROOT / "results/optimization_ordered_frames"


@torch.inference_mode()
def ordered_features(frames, device, splits=("train", "validation")):
    parses=[[order_parts(c) for c in frame.text] for frame in frames]
    phrases=list(dict.fromkeys(p for batch in parses for pair in batch for p in pair))
    model=load_model(device)
    text={}
    for i in range(0,len(phrases),48):
        block=phrases[i:i+48]
        text.update(zip(block,model.get_global_text_embeds(block)))
    outputs=[]
    for split,frame,pairs in zip(splits,frames,parses):
        cache=DEST/f"{split}_frames.npz"
        clips=None
        wavs=(EVAL if split=="evaluation" else DATA)/"wav"/split
        if cache.is_file():
            with np.load(cache) as data:
                np.testing.assert_array_equal(data["names"], frame.wav_file_name)
                np.testing.assert_array_equal(data["captions"], frame.text)
                clips=data["frames"]
                lengths=data["frame_counts"]
        else:
            lengths=np.zeros(len(frame),dtype=int)
            for i,pair in enumerate(pairs):
                if pair:
                    info=sf.info(wavs/frame.wav_file_name.iloc[i])
                    assert info.samplerate==16000
                    lengths[i]=min(64,max(1,(info.frames-400)//160//16+1))
        features=torch.zeros((len(frame),5),device=device)
        indices=[i for i,pair in enumerate(pairs) if pair and lengths[i]>=4]
        assert indices and len(indices)<len(frame)
        chunk=64 if clips is not None else 4
        chunks=OUT/f"{split}_chunks"
        if clips is None:
            chunks.mkdir(parents=True,exist_ok=True)
        for start in range(0,len(indices),chunk):
            rows=indices[start:start+chunk]
            batch=frame.iloc[rows]
            part=chunks/f"{start:05d}.npz"
            if clips is None:
                if part.is_file():
                    with np.load(part) as saved:
                        valid=(np.array_equal(saved["names"],batch.wav_file_name) and
                               np.array_equal(saved["captions"],batch.text) and
                               saved["scores"].shape==(len(batch),5) and np.isfinite(saved["scores"]).all())
                        if valid:
                            features[rows]=torch.from_numpy(saved["scores"]).to(device)
                            continue
                _,dense=extract_audio(model,[str(wavs/name) for name in batch.wav_file_name])
                vectors=dense.to(torch.float16).float()
            else:
                vectors=torch.from_numpy(clips[rows]).to(device,dtype=torch.float32)
            tokens=torch.stack([torch.stack([text[p] for p in pairs[i]]) for i in rows])
            similarity=tokens@vectors.transpose(1,2)
            time=torch.arange(vectors.shape[1],device=device)
            valid=time[None]<torch.as_tensor(lengths[rows],device=device)[:,None]
            similarity=similarity.masked_fill(~valid[:,None],-torch.inf)
            a,b=similarity.unbind(1)
            energy=(a[:,:,None]+b[:,None,:])*.5
            delta=time[None,:]-time[:,None]

            def best(direction):
                return energy.masked_fill(~direction,-torch.inf).flatten(1).amax(1)

            unordered=energy.flatten(1).amax(1)
            forward=best(delta>=1)
            reverse=best(delta<=-1)
            separated=best(delta>=3)-best(delta<=-3)
            values=torch.stack((a.amax(1),b.amax(1),forward-reverse,forward-unordered,separated),1)
            features[rows]=values
            if clips is None:
                scratch=part.with_suffix(".partial.npz")
                np.savez(scratch,names=batch.wav_file_name.to_numpy(dtype=str),captions=batch.text.to_numpy(dtype=str),
                         scores=values.cpu().numpy())
                scratch.replace(part)
                if start%128==0:
                    print(split,start+len(rows),"/",len(indices),flush=True)
        assert torch.isfinite(features).all()
        marked=np.zeros(len(frame),dtype=bool)
        marked[indices]=True
        outputs.append((features,marked))
        print(split,len(indices),"explicit order examples",flush=True)
    return outputs




def read_ordered_scores(path, frame, device):
    with np.load(path) as data:
        np.testing.assert_array_equal(data["names"], frame.wav_file_name)
        np.testing.assert_array_equal(data["captions"], frame.text)
        scores=data["features"]
    assert scores.shape==(len(frame),5) and np.isfinite(scores).all()
    return torch.from_numpy(scores).to(device)


def read_test_scores(frame, device):
    return read_ordered_scores(OUT/"test_ordered_features.npz", frame, device)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",nargs="?",choices=("test","evaluation"),default="test")
    split=parser.parse_args().split
    metadata=EVAL/"meta_data/evaluation.csv" if split=="evaluation" else DATA/"meta_data/test_average.csv"
    frame=pd.read_csv(metadata,usecols=["wav_file_name","text"])
    device="cuda" if split=="evaluation" and torch.cuda.is_available() else "cpu"
    ((scores,marked),)=ordered_features([frame],device,(split,))
    OUT.mkdir(exist_ok=True)
    destination=OUT/f"{split}_ordered_features.npz"
    temporary=destination.with_suffix(".partial.npz")
    np.savez(temporary,names=frame.wav_file_name.to_numpy(dtype=str),captions=frame.text.to_numpy(dtype=str),
             features=scores.cpu().numpy(),marked=marked)
    temporary.replace(destination)
