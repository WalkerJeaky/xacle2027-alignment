"""Factorial test of centered event-order and phrase-coverage similarities."""
import hashlib
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn.functional import normalize

from check_cosine_geometry import FOLDER as PRIOR, WEIGHT, similarity
from check_short_events import summarize
from event_coverage import phrases
from experiment import BASE, XACLEBaselineModel, load_config
from fit_event_coverage import OUT, TEMPORAL, fit_fold, inputs
from temporal_alignment import infer, local_features
from temporal_audio import clauses

FOLDER = OUT.parent / "phrase_centering"


def unit(array):
    return array / np.maximum(np.linalg.norm(array,axis=-1,keepdims=True),1e-12)


def encode_parts(model,captions):
    parts = list(dict.fromkeys(p for c in captions for p in (clauses(c) or phrases(c))))
    result = {}
    for i in range(0,len(parts),32):
        batch = parts[i:i+32]
        result.update(zip(batch,normalize(model.encoder.encode_text(batch).float()).cpu().numpy()))
    return result


@torch.inference_mode()
def cached_parts(captions,device):
    config_path="chkpt/trained_baseline_model/config.json"
    config=load_config(config_path)
    checkpoint=BASE/config["m2d_clap"]["checkpoint"]
    stat=checkpoint.stat()
    digest=hashlib.sha256("\0".join(captions).encode())
    digest.update((BASE/config_path).read_bytes())
    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    signature=digest.hexdigest()
    path=FOLDER/f"optimization_parts_{device}.npz"
    if path.is_file():
        with np.load(path) as cached:
            if cached["signature"].item()==signature:
                values=cached["features"]
                assert values.shape==(len(cached["parts"]),768) and np.isfinite(values).all()
                return dict(zip(cached["parts"],values))
    model=XACLEBaselineModel(config).to(device).eval()
    lookup=encode_parts(model,captions)
    partial=path.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez(partial,signature=signature,parts=np.asarray(list(lookup),dtype=str),
             features=np.stack(list(lookup.values())))
    try:
        partial.replace(path)
    except PermissionError:
        if not path.is_file():
            raise
        partial.unlink()
    return lookup


def local_scores(captions,features,windows,lookup,am,wm,tm):
    audio = unit(features[:,:768]-am)
    windows = unit(windows-wm)
    events = np.zeros((len(audio),5),np.float32)
    scores = np.zeros((len(audio),4,2),np.float32)
    marked = np.zeros(len(audio),bool)
    for i,c in enumerate(captions):
        ordered = clauses(c)
        parts = ordered or phrases(c)
        if not parts:
            continue
        embeds = np.stack([lookup[p] for p in parts])
        embeds = unit(embeds-tm)
        match = windows[i] @ embeds.T
        if ordered:
            marked[i] = True
            scores[i] = match
        else:
            full = audio[i] @ embeds.T
            best = match.max(0)
            events[i] = [1,full.max(),best.max(),full.min(),best.min()]
    order = local_features(windows,features[:,768:1536],scores,marked)[2]
    return order,events


def read_windows(split,frame):
    with np.load(TEMPORAL/f"{split}.npz") as data:
        np.testing.assert_array_equal(data["names"],frame.wav_file_name)
        return data["audio"]


def write_slices(frame):
    masks = {"explicit_order":frame.text.map(lambda c: bool(clauses(c))),
             "multiple_phrases":frame.text.map(lambda c: bool(phrases(c)))}
    rows = []
    for name,mask in masks.items():
        g = frame.loc[mask]
        rows.append(dict(subset=name,n=len(g),**{mode:spearmanr(g.average_score,g[mode]).statistic
                         for mode in ("reference","centered","order","coverage_local","both")}))
    pd.DataFrame(rows).to_csv(FOLDER/"slices.csv",index=False)


@torch.inference_mode()
def main():
    FOLDER.mkdir(exist_ok=True)
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    device = cfg["device"]
    train,x = inputs("train",device)
    valid,v = inputs("validation",device)
    model = XACLEBaselineModel(cfg).to(device).eval()
    lookup = encode_parts(model,list(train.text)+list(valid.text))
    del model
    wtrain,wval = read_windows("train",train),read_windows("validation",valid)
    xcpu,vcpu = x[0].cpu().numpy(),v[0].cpu().numpy()
    # Zero-centering control must reproduce the previous implementation before training.
    for split,f,features,w,old in (("train",train,xcpu,wtrain,x),("validation",valid,vcpu,wval,v)):
        order,events = local_scores(f.text,features,w,lookup,0,0,0)
        np.testing.assert_allclose(order,old[1].cpu().numpy(),atol=.00002)
        np.testing.assert_allclose(events,old[2].cpu().numpy(),atol=.00002)
        print("Verified uncentered features",split,flush=True)
    frame = pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(frame.wav_file_name,valid.wav_file_name)
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    systems = ("order","coverage_local","both")
    rows = []
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        suffix = "" if fold=="all" else "_heldout"
        tx,vx = [z[keep] for z in x],[z[take] for z in v]
        first = ~train.text[keep].duplicated().to_numpy()
        am,tm = tx[0][:,:768].mean(0),tx[0][first,768:1536].mean(0)
        wm = wtrain[keep].mean(axis=(0,1),dtype=np.float64).astype(np.float32)
        means = (am.cpu().numpy(),wm,tm.cpu().numpy())
        tr = local_scores(train.text[keep],xcpu[keep],wtrain[keep],lookup,*means)
        va = local_scores(valid.text[take],vcpu[take],wval[take],lookup,*means)
        tr,va = [[torch.from_numpy(z).to(device) for z in pair] for pair in (tr,va)]
        a,b = [similarity(features[0],"centered",am,tm,None) for features in (tx,vx)]
        truth = valid.average_score[take]
        y = torch.tensor(train.average_score[keep].to_numpy(),dtype=torch.float32,device=device)
        scores = {s:spearmanr(truth,frame.loc[take,s+suffix]).statistic for s in ("reference","centered")}
        for name in systems:
            training = [tx[0],tx[1] if name=="coverage_local" else tr[0],tx[2] if name=="order" else tr[1]]
            query = [vx[0],vx[1] if name=="coverage_local" else va[0],vx[2] if name=="order" else va[1]]
            pred,heads,_ = fit_fold(training,query,y,row,weights.loc[fold],(a,b,WEIGHT))
            p = pred["coverage"]
            frame.loc[take,name+suffix] = p
            scores[name] = spearmanr(truth,p).statistic
            if fold=="all":
                head = heads["coverage"]
                assert np.max(np.abs(infer(head,query[0],[*query[1:],b])-p))<.01001
                head.update(audio_mean=am,text_mean=tm,window_mean=torch.from_numpy(wm),local_mode=name)
                torch.save(head,FOLDER/f"{name}.pt")
            del heads
        rows.append(dict(fold=fold,**scores))
        print(fold,scores,flush=True)
    pd.DataFrame(rows).to_csv(FOLDER/"comparison.csv",index=False)
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    write_slices(frame)
    for name in systems:
        dest = FOLDER/name
        dest.mkdir(exist_ok=True)
        summarize(frame,params.drop("all").index,("reference","centered",name),dest)


if __name__=="__main__":
    main()
