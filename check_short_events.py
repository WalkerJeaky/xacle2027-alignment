"""Test short-time acoustic features and their interactions with caption embeddings."""
from concurrent.futures import ThreadPoolExecutor
import re

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import find_peaks
from scipy.stats import rankdata, spearmanr

from alignment_ridge import META
from fit_event_coverage import OUT, TEMPORAL, fit_fold, inputs
from temporal_alignment import infer

FOLDER = OUT.parent / "short_events"
WINDOW = np.hanning(320).astype(np.float32)


def acoustic(path):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz: {path}")
    wav = samples[:160000].mean(axis=1)
    if len(wav) < 640:
        wav = np.pad(wav, (0, 640-len(wav)))
    frames = np.lib.stride_tricks.sliding_window_view(wav,320)[::160]
    power = np.abs(np.fft.rfft(frames*WINDOW,axis=1))**2
    values = []
    for start,stop in ((1,11),(11,41),(41,161)):
        energy = power[:,start:stop].sum(1)
        envelope = np.log1p(energy / max(energy.mean(),1e-8))
        rise = np.maximum(np.diff(envelope),0)
        peaks,_ = find_peaks(envelope,prominence=.4,distance=5)
        values.extend([np.quantile(envelope,.95)-np.median(envelope),np.quantile(rise,.95),
                       rise.max(),len(peaks)*100/len(envelope)])
    return np.asarray(values,np.float32)


def load_acoustics(split,frame,device):
    cache = FOLDER/f"{split}.npz"
    if not cache.exists():
        paths = [META.parent/"wav"/split/name for name in frame.wav_file_name]
        with ThreadPoolExecutor(max_workers=4) as workers:
            values = np.stack(list(workers.map(acoustic,paths)))
        tmp = FOLDER/f"{split}.partial.npz"
        np.savez(tmp,features=values,names=frame.wav_file_name.to_numpy(dtype=str))
        tmp.replace(cache)
    with np.load(cache) as d:
        np.testing.assert_array_equal(d["names"],frame.wav_file_name)
        assert np.isfinite(d["features"]).all()
        return torch.from_numpy(d["features"]).to(device)


def interaction(audio,text,mean_audio,mean_text,basis):
    coordinates = (text-mean_text) @ basis
    products = (audio-mean_audio)[:,:,None]*coordinates[:,None,:]
    return torch.cat([audio,products.flatten(1)],dim=1)


def summarize(frame, sources, systems=("reference","acoustic","interaction"), folder=FOLDER):
    full = frame[["average_score",*systems]].to_numpy()
    held = frame[["average_score",*(s+"_heldout" for s in systems)]].to_numpy()
    marked = frame.text.str.contains(
        r"\b(?:click|clap|bang|tap|knock|beep|snap|pop|tick|thud|crack)(?:s|ing|ping|king|ked|ed)?\b",
        flags=re.I,regex=True).to_numpy()
    ids = frame.model_name.to_numpy()
    groups = list(frame.groupby("text").indices.values())
    def corr(values):
        return np.corrcoef(rankdata(values,axis=0).T)[0,1:]
    def metrics(ix):
        macro = np.mean([corr(held[ix[ids[ix]==s]]) for s in sources],axis=0)
        return np.stack([corr(full[ix]),macro,corr(full[ix[marked[ix]]])])
    point = metrics(np.arange(len(frame)))
    rng = np.random.default_rng(42)
    boot = np.stack([metrics(np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))]))
                     for _ in range(2000)])
    rows = []
    for model,base in ((1,0),(2,0),(2,1)):
        lo,hi = np.quantile(boot[:,:,model]-boot[:,:,base],[.025,.975],axis=0)
        for i,metric in enumerate(("overall","heldout_macro","short_sound_words")):
            rows.append(dict(metric=metric,system=systems[model],reference=systems[base],srcc=point[i,model],
                             reference_srcc=point[i,base],delta=point[i,model]-point[i,base],low=lo[i],high=hi[i]))
    pd.DataFrame(rows).to_csv(folder/"paired_srcc.csv",index=False)


@torch.inference_mode()
def main():
    FOLDER.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train,x = inputs("train",device)
    valid,v = inputs("validation",device)
    a = load_acoustics("train",train,device)
    b = load_acoustics("validation",valid,device)
    frame = pd.read_csv(OUT/"predictions.csv").rename(columns={"coverage":"reference","coverage_heldout":"reference_heldout"})
    np.testing.assert_array_equal(frame.wav_file_name,valid.wav_file_name)
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    rows = []
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        training,query = [z[keep] for z in x],[z[take] for z in v]
        y = torch.as_tensor(train.average_score[keep].to_numpy(),device=device,dtype=torch.float32)
        truth = valid.average_score[take]
        suffix = "" if fold=="all" else "_heldout"
        record = dict(fold=fold,reference=spearmanr(truth,frame.loc[take,"reference"+suffix]).statistic)
        # Derive 16 semantic directions from unique training captions in the current fold.
        first = ~train.text[keep].duplicated().to_numpy()
        text = training[0][:,768:1536]
        unique = text[first]
        mt,ma = unique.mean(0),a[keep].mean(0)
        centered = unique-mt
        basis = torch.linalg.eigh(centered.T @ centered)[1][:,-16:].contiguous()
        for name in ("acoustic","interaction"):
            u,w = a[keep],b[take]
            if name=="interaction":
                u = interaction(u,text,ma,mt,basis)
                w = interaction(w,query[0][:,768:1536],ma,mt,basis)
            preds,heads,_ = fit_fold(training,query,y,row,weights.loc[fold],(u,w,.03))
            pred = preds["coverage"]
            frame.loc[take,name+suffix] = pred
            record[name] = spearmanr(truth,pred).statistic
            if fold=="all":
                head = heads["coverage"]
                assert np.max(np.abs(infer(head,query[0],[*query[1:],w])-pred))<.01001
                if name=="interaction":
                    head.update(audio_mean=ma,text_mean=mt,caption_basis=basis)
                torch.save(head,FOLDER/f"{name}.pt")
            del heads
        rows.append(record)
        print(record,flush=True)
    pd.DataFrame(rows).to_csv(FOLDER/"comparison.csv",index=False)
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    summarize(frame,params.drop("all").index)


if __name__=="__main__":
    main()
