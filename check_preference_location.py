"""Listener preference supervision and caption-conditioned temporal pooling."""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.nn import functional as F
from torch.utils.data import DataLoader
from event_coverage import phrases
from scipy.stats import spearmanr, rankdata
from check_three_routes import (FOLDER as PRIOR, META, TEMPORAL, OUT, WEIGHT, inputs,
    fit, fold_features, encode_parts, read_windows, BASE, load_config, XACLEBaselineModel,
    survival_targets, ordered_parts, add_middle_parts, predict_head)
from datasets.xacle_baseline_dataset import get_infdataset

FOLDER = OUT.parent / "preference_location"
SYSTEMS = {"pairs": ("hard", "preference"), "location": ("shifted", "aligned")}


def pair_labels(frame, ratings, dev):
    rng = np.random.default_rng(812)
    pairs = []
    for source in sorted(set(frame.model_name) - {"audiocaps"}):
        ids = np.flatnonzero(frame.model_name.to_numpy() == source)
        a = rng.integers(len(ids), size=8192)
        b = (a + rng.integers(1, len(ids), size=len(a))) % len(ids)
        pairs.append(np.stack([ids[a], ids[b]]))
    i, j = np.concatenate(pairs, axis=1)
    diff = ratings[i,:,None] - ratings[j,None,:]
    soft = ((diff>0) + .5*(diff==0)).mean((1,2))
    d = diff.mean((1,2))
    return [(torch.from_numpy(i).to(dev), torch.from_numpy(j).to(dev),
             torch.tensor(p, dtype=torch.float32, device=dev)) for p in ((d>0)+.5*(d==0),soft)]


def time_regions(model,wavs):
    enc = model.encoder.encoder
    spec = enc.to_normalized_feature(wavs.reshape(len(wavs),-1))
    tokens = enc.encode_lms(spec)
    grid = tokens.reshape(len(wavs),enc.backbone.grid_size()[0],-1,tokens.shape[-1])
    # All time tokens are used once; each bin spans approximately 0.8 seconds.
    bins = torch.tensor_split(grid,12,dim=2)
    return torch.stack([F.normalize(enc.backbone.audio_proj(b.flatten(1,2)).float()) for b in bins],dim=1)


def parts_for(c):
    return ordered_parts(c) or phrases(c) or (c,)


def live_location(name,head,model,wavs,captions,lookup):
    parts = [parts_for(c) for c in captions]
    missing = list(dict.fromkeys(p for row in parts for p in row if p not in lookup))
    if missing:
        lookup.update(zip(missing,F.normalize(model.encoder.encode_text(missing).float()).cpu().numpy()))
    regions = time_regions(model,wavs).cpu().numpy()
    maps = np.full((len(parts),max(map(len,parts)),12),np.nan,np.float32)
    for i,row in enumerate(parts):
        maps[i,:len(row)] = np.stack([lookup[p] for p in row]) @ regions[i].T
    return pool(torch.from_numpy(maps).to(wavs.device),head["attention"],name=="shifted")


def location_inputs(model,cfg,train,valid,lookup):
    add_middle_parts(model,list(train.text)+list(valid.text),lookup)
    result = []
    for split,frame in (("train",train),("validation",valid)):
        target = FOLDER/f"{split}_maps.npz"
        if not target.exists():
            data = get_infdataset(cfg[split+"_list"],Path(cfg["wav_dir"])/split,cfg["max_len"],
                                  cfg["m2d_clap"]["sample_rate"])
            np.testing.assert_array_equal(frame.wav_file_name,data.df.wav_file_name)
            parts = [parts_for(c) for c in frame.text]
            missing = list(dict.fromkeys(p for row in parts for p in row if p not in lookup))
            for start in range(0,len(missing),32):
                batch = missing[start:start+32]
                lookup.update(zip(batch,F.normalize(model.encoder.encode_text(batch).float()).cpu().numpy()))
            maps = np.full((len(frame),max(map(len,parts)),12),np.nan,np.float32)
            n = 0
            for batch in DataLoader(data,batch_size=8,collate_fn=data.collate_fn):
                regions = time_regions(model,batch["wavs"].to(cfg["device"])).cpu().numpy()
                for region in regions:
                    emb = np.stack([lookup[p] for p in parts[n]])
                    maps[n,:len(emb)] = emb @ region.T
                    n += 1
                if n%1000==0: print(split,n,flush=True)
            assert n==len(frame) and np.isfinite(maps[:,0]).all()
            tmp = target.with_suffix(".partial.npz")
            np.savez(tmp,names=frame.wav_file_name.to_numpy(dtype=str),maps=maps)
            tmp.replace(target)
        with np.load(target) as data:
            np.testing.assert_array_equal(frame.wav_file_name,data["names"])
            result.append(data["maps"])
    return result


def pool(maps,params,shifted):
    mask = torch.isfinite(maps[:,:,0])
    v = maps.nan_to_num()
    time = torch.linspace(-1,1,v.shape[-1],device=v.device)
    # Shift keys only in the control. Values and their timestamps stay paired.
    keys = v.roll(5,dims=-1) if shifted else v
    weights = (params[0].exp().clamp(max=100)*keys + params[1]*time).softmax(-1)
    support = (weights*v).sum(-1)
    when = (weights*time).sum(-1)
    end = (mask.sum(1)-1)[:,None]
    return torch.stack([support.masked_fill(~mask,2).min(1).values,
                        support.masked_fill(~mask,-2).max(1).values,
                        when.gather(1,end)[:,0]-when[:,0]],dim=1)


def train_attention(train,valid,y,shifted,dev):
    a,b = [torch.from_numpy(z).to(dev) for z in (train,valid)]
    params = torch.tensor([3.,0.],device=dev,requires_grad=True)
    readout = torch.tensor([.5,.5,0.,0.],device=dev,requires_grad=True)
    baseline = pool(a,params.detach(),shifted)
    mean,sd = baseline.mean(0),baseline.std(0).clamp_min(.001)
    truth = y.sum(1)
    truth = (truth-truth.mean())/truth.std().clamp_min(.001)
    optim = torch.optim.Adam([params,readout],lr=.01)
    rng = np.random.default_rng(91)
    for _ in range(12):
        for batch in np.array_split(rng.permutation(len(a)),24):
            features = (pool(a[batch],params,shifted)-mean)/sd
            loss = (features@readout[:3]+readout[3]-truth[batch]).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    params = params.detach()
    return pool(a,params,shifted),pool(b,params,shifted),params


@torch.no_grad()
def frozen_check():
    """Perturb only attention keys of the fitted aligned model on validation."""
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    dev = cfg["device"]
    frame,v = inputs("validation",dev)
    model = XACLEBaselineModel(cfg).to(dev).eval()
    lookup = encode_parts(model,frame.text)
    head = torch.load(FOLDER/"aligned.pt",map_location=dev,weights_only=True)
    means = [head[k].cpu().numpy() for k in ("audio_mean","window_mean","text_mean")]
    features = fold_features(frame,v,read_windows("validation",frame),lookup,means,dev)
    with np.load(FOLDER/"validation_maps.npz") as data:
        np.testing.assert_array_equal(data["names"],frame.wav_file_name)
        maps = torch.from_numpy(data["maps"]).to(dev)
    reference = pd.read_csv(FOLDER/"location.csv")
    np.testing.assert_array_equal(reference.wav_file_name,frame.wav_file_name)
    preds = frame[["wav_file_name","text","average_score"]].copy()
    for name,shift in (("aligned",False),("shifted_keys",True)):
        preds[name] = predict_head(head,[*features,pool(maps,head["attention"],shift)])
    assert np.max(np.abs(reference.aligned-preds.aligned))<.01001
    preds.to_csv(FOLDER/"frozen_shift.csv",index=False)
    arr = preds[["average_score","aligned","shifted_keys"]].to_numpy()
    def delta(a):
        cor = np.corrcoef(rankdata(a,axis=0).T)[0]
        return cor[1]-cor[2]
    groups = list(preds.groupby("text").indices.values())
    rng = np.random.default_rng(42)
    boot = [delta(arr[np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))])])
            for _ in range(2000)]
    lo,hi = np.quantile(boot,[.025,.975])
    pd.DataFrame([dict(delta=delta(arr),low=lo,high=hi)]).to_csv(FOLDER/"frozen_shift_paired.csv",index=False)
    print("Frozen aligned minus shifted",delta(arr),lo,hi)


def run(stage):
    FOLDER.mkdir(exist_ok=True)
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    dev = cfg["device"]
    train,x = inputs("train",dev)
    valid,v = inputs("validation",dev)
    wt,wv = read_windows("train",train),read_windows("validation",valid)
    model = XACLEBaselineModel(cfg).to(dev).eval()
    with torch.no_grad():
        lookup = encode_parts(model,list(train.text)+list(valid.text))
        if stage == "location":
            train_maps,valid_maps = location_inputs(model,cfg,train,valid,lookup)
    del model
    frame = pd.read_csv(PRIOR/"ratings.csv")
    np.testing.assert_array_equal(valid.wav_file_name,frame.wav_file_name)
    target = survival_targets(train)
    ratings = np.stack(pd.read_csv(META/"train.csv").groupby("wav_file_name").score.apply(list).loc[train.wav_file_name])
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        suffix = "" if fold=="all" else "_heldout"
        tx,vx = [z[keep] for z in x],[z[take] for z in v]
        first = ~train.text[keep].duplicated().to_numpy()
        means = (tx[0][:,:768].mean(0).cpu().numpy(),wt[keep].mean((0,1),dtype=np.float64).astype(np.float32),
                 tx[0][first,768:1536].mean(0).cpu().numpy())
        tr,va = [fold_features(f,z,w,lookup,means,dev) for f,z,w in
                 ((train[keep],tx,wt[keep]),(valid[take],vx,wv[take]))]
        y = torch.from_numpy(target[keep]).to(dev)
        strengths = [row.direction, weights.loc[fold,"coverage"],WEIGHT]
        if stage=="pairs":
            labels = pair_labels(train[keep],ratings[keep],dev)
            replay = fit(tr,va,strengths,y,row,True)[0]
            assert np.max(np.abs(replay - frame.loc[take,"ordinal"+suffix]))<.01001
        for idx,name in enumerate(SYSTEMS[stage]):
            a,b,w = list(tr),list(va),list(strengths)
            if stage=="location":
                af,bf,attention = train_attention(train_maps[keep],valid_maps[take],y,name=="shifted",dev)
                a.append(af)
                b.append(bf)
                w.append(WEIGHT)
            with torch.no_grad():
                pred,head,_ = fit(a,b,w,y,row,True,labels[idx] if stage=="pairs" else None)
            assert np.isfinite(pred).all()
            frame.loc[take,name+suffix] = pred
            if fold=="all":
                assert np.max(np.abs(predict_head(head,b)-pred))<.01001
                head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                if stage=="location":
                    head["attention"] = attention
                torch.save(head,FOLDER/f"{name}.pt")
            print(fold,name,spearmanr(frame.average_score[take],pred).statistic,flush=True)
    frame.to_csv(FOLDER/f"{stage}.csv",index=False)
    report(frame,stage)


def report(frame,stage,names=None,folder=FOLDER):
    if names is None:
        names = ["ordinal",*SYSTEMS[stage]]
    full = frame[["average_score",*names]].to_numpy()
    held = frame[["average_score",*(s+"_heldout" for s in names)]].to_numpy()
    ids = frame.model_name.to_numpy()
    sources = sorted(set(ids)-{"audiocaps"})
    def corr(a):
        return np.corrcoef(rankdata(a,axis=0).T)[0,1:]
    def metrics(ix):
        return np.stack([corr(full[ix]),np.mean([corr(held[ix[ids[ix]==s]]) for s in sources],axis=0)])
    point = metrics(np.arange(len(ids)))
    groups = list(frame.groupby("text").indices.values())
    rng = np.random.default_rng(42)
    boots = np.stack([metrics(np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))]))
                      for _ in range(2000)])
    rows = []
    for i,j in ((1,0),(2,0),(2,1)):
        lo,hi = np.quantile(boots[:,:,i]-boots[:,:,j],[.025,.975],axis=0)
        for k,metric in enumerate(("overall","heldout_macro")):
            rows.append(dict(system=names[i],base=names[j],metric=metric,srcc=point[k,i],
                             delta=point[k,i]-point[k,j],low=lo[k],high=hi[k]))
    pd.DataFrame(rows).to_csv(folder/f"{stage}_paired.csv",index=False)
    details = []
    for s in sources:
        arr = held[ids==s]
        i,j = np.where(arr[:,0,None]-arr[:,0]>=2)
        for c,name in enumerate(names,1):
            d = arr[i,c]-arr[j,c]
            details.append(dict(source=s,system=name,srcc=corr(arr)[c-1],n_pairs=len(d),
                                reversal=np.mean((d<0)+.5*(d==0))))
    pd.DataFrame(details).to_csv(folder/f"{stage}_sources.csv",index=False)
    print(names,point,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=[*SYSTEMS,"frozen_check"])
    stage = parser.parse_args().stage
    if stage=="frozen_check":
        frozen_check()
    else:
        run(stage)
