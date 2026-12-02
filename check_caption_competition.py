"""Test audio margins against similar training captions and a random-caption control."""
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from fit_event_coverage import OUT, TEMPORAL, fit_fold, inputs
from temporal_alignment import infer

FOLDER = OUT.parent / "caption_competition"
WEIGHT = .03


def caption_keys(captions):
    return np.asarray([" ".join(t.casefold().split()) for t in captions])


def margins(features, captions, bank, bank_keys, random_control=False):
    keys = caption_keys(captions)
    positions = {key:i for i,key in enumerate(bank_keys)}
    rows = []
    for start in range(0,len(keys),128):
        audio, text = features[start:start+128,:768], features[start:start+128,768:1536]
        similarity = text @ bank.T
        batch_keys = keys[start:start+128]
        for i,key in enumerate(batch_keys):
            if key in positions:
                similarity[i,positions[key]] = -torch.inf
        similarity.masked_fill_(similarity >= .99999, -torch.inf)
        if random_control:
            allowed = similarity.isfinite().cpu().numpy()
            choices = []
            for key, mask in zip(batch_keys,allowed):
                seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")
                choices.append(np.random.default_rng(seed).choice(np.flatnonzero(mask),32,replace=False))
            idx = torch.as_tensor(np.stack(choices),device=features.device)
        else:
            best,idx = similarity.topk(32)
            assert torch.isfinite(best).all()
        match = (audio * text).sum(1)
        others = (audio[:,None,:] * bank[idx]).sum(2)
        rows.append(torch.stack([match-others[:,:8].amax(1),match-others.mean(1)],dim=1))
    return torch.cat(rows)


def intervals(frame, folds, systems, folder):
    full = frame[["average_score",*systems]].to_numpy()
    held = frame[["average_score",*(n+"_heldout" for n in systems)]].to_numpy()
    ids = frame.model_name.to_numpy()
    assert np.isfinite(full).all() and np.isfinite(held[ids!="audiocaps"]).all()
    groups = list(frame.groupby("text").indices.values())
    def corr(data):
        return np.corrcoef(rankdata(data,axis=0).T)[0,1:]
    def score(ix):
        return np.stack([corr(full[ix]),np.mean([corr(held[ix[ids[ix]==s]]) for s in folds],axis=0)])
    rng = np.random.default_rng(42)
    point = score(np.arange(len(frame)))
    draws = np.stack([score(np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))]))
                      for _ in range(2000)])
    rows = []
    for ref in (0,1):
        bounds = np.quantile(draws[:,:,2]-draws[:,:,ref],[.025,.975],axis=0)
        for i,metric in enumerate(("overall","heldout_macro")):
            rows.append(dict(metric=metric,reference=systems[ref],delta=point[i,2]-point[i,ref],
                             low=bounds[0,i],high=bounds[1,i]))
    pd.DataFrame(rows).to_csv(folder/"paired_srcc.csv",index=False)


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train,x = inputs("train",device)
    valid,v = inputs("validation",device)
    FOLDER.mkdir(exist_ok=True)
    old = pd.read_csv(OUT/"predictions.csv")
    np.testing.assert_array_equal(valid.wav_file_name,old.wav_file_name)
    frame = old[["wav_file_name","text","average_score","model_name"]].copy()
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    report = []
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        training,query = [z[keep] for z in x],[z[take] for z in v]
        tc,vc = train.text[keep].to_numpy(),valid.text[take].to_numpy()
        bank_keys,first = np.unique(caption_keys(tc),return_index=True)
        bank = training[0][first,768:1536].contiguous()
        y = torch.as_tensor(train.average_score[keep].to_numpy(),dtype=torch.float32,device=device)
        suffix = "" if fold=="all" else "_heldout"
        stats = dict(fold=fold,bank_captions=len(bank))
        for name in ("reference","random","similar"):
            extra = None
            if name!="reference":
                a = margins(training[0],tc,bank,bank_keys,name=="random")
                b = margins(query[0],vc,bank,bank_keys,name=="random")
                extra = (a,b,WEIGHT)
            predictions,heads,_ = fit_fold(training,query,y,row,weights.loc[fold],extra)
            pred = predictions["coverage"]
            if name=="reference":
                assert np.max(np.abs(pred-old.loc[take,"coverage"+suffix]))<.01001
            if fold=="all" and name=="similar":
                head = heads["coverage"]
                head.update(bank=bank.cpu(),bank_keys=bank_keys.tolist())
                replay = infer(head,query[0],[query[1],query[2],b])
                assert np.max(np.abs(replay-pred))<.01001
                torch.save(head,FOLDER/"similar.pt")
            stats[name] = spearmanr(valid.average_score[take],pred).statistic
            frame.loc[take,name+suffix] = pred
            del heads
        report.append(stats)
        print(stats,flush=True)
    result = pd.DataFrame(report).set_index("fold")
    result.to_csv(FOLDER/"comparison.csv")
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    intervals(frame,params.drop("all").index,["reference","random","similar"],FOLDER)


if __name__ == "__main__":
    main()
