"""Compare generator feature suppression and an interactive scoring head."""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch import nn

from check_external_srcc import DEST, FINELAP
from check_laion_srcc import (BASE, DEV, LOC, META, OUT, TEMPORAL, WEIGHT, XACLEBaselineModel,
                             cache, encode_parts, fit, fold_features, inputs, load_config,
                             predict_head, read_windows, report, survival_targets, train_attention)
from check_preference_location import parts_for
from check_three_routes import decode, ordered_parts
from match_features import with_products
from relate_supervision import auxiliary_scores, calibrated_targets

RESULTS = OUT.parent / "finelap_generalization"
AUDIOVERSE = OUT.parent / "audioverse"
GLOBAL_BLOCKS = (0, 5)
NAMES = {"source": "finelap_source_cv", "mlp": "finelap_mlp_cv",
         "mlp_full": "finelap_mlp_full_cv", "audioverse": "finelap_audioverse_cv",
         "audioverse_weight": "finelap_audioverse_weight_cv"}
AUDIOVERSE_GRIDS = {"audioverse": (.03,.3,1.), "audioverse_weight": (1.,3.,10.)}


def source_regressors(frame):
    """Fit source differences within captions and control for within-caption score differences."""
    sources = frame.model_name.to_numpy()
    matched = sources != "audiocaps"
    subset = frame[matched]
    dummies = pd.get_dummies(subset.model_name, dtype=np.float32)
    controls = dummies.assign(score=subset.average_score)
    residual = controls - controls.groupby(subset.text).transform("mean")
    informative = residual.iloc[:, :-1].abs().sum(axis=1).to_numpy() > 0
    return (np.flatnonzero(matched)[informative],
            torch.as_tensor(residual.to_numpy(dtype=np.float32)[informative],device=DEV))


def nuisance_axes(features, rows, controls):
    projections = []
    for index in GLOBAL_BLOCKS:
        x = features[index]
        dims = (x.shape[1]-1)//3
        audio = x[:, :dims]
        mean = audio.mean(0)
        scale = audio.std(0,unbiased=False).clamp_min(1e-6)
        z = (audio[rows]-mean)/scale
        # Remove caption-level offsets from the audio data through the centered design.
        slope = torch.linalg.solve(controls.T @ controls + .01*torch.eye(controls.shape[1],device=x.device),
                                   controls.T @ z)
        _, values, vt = torch.linalg.svd(slope[:-1],full_matrices=False)
        axes = vt[:min(4,int((values>1e-4).sum().item()))].T.contiguous()
        projections.append({"index":index,"mean":mean,"scale":scale,"axes":axes})
    return projections


def suppress(features, projections, strength):
    result = list(features)
    if strength == 0:
        return result
    for p in projections:
        x = features[p["index"]]
        width = p["mean"].numel()
        audio = (x[:, :width]-p["mean"])/p["scale"]
        audio = x[:, :width]-strength*((audio @ p["axes"]) @ p["axes"].T)*p["scale"]
        text = x[:, width:2*width]
        cosine = nn.functional.cosine_similarity(audio,text).unsqueeze(1)
        result[p["index"]] = torch.cat((audio,text,cosine,audio*text),dim=1)
    return result


def caption_features(captions, device):
    return torch.tensor([[min(len(parts_for(c)),8), bool(ordered_parts(c))]
                         for c in captions],dtype=torch.float32,device=device)


def standardize_mlp(features, captions, stats):
    blocks = []
    for x,s in zip([*features,caption_features(captions,features[0].device)],stats):
        x = (x-s["mean"])/s["scale"]
        if "basis" in s:
            x = (x @ s["basis"])/s["pca_scale"]
        blocks.append(x)
    return torch.cat(blocks,dim=1)


def mlp_stats(features,captions,compress):
    stats = []
    for i,x in enumerate([*features,caption_features(captions,features[0].device)]):
        s = dict(mean=x.mean(0),scale=x.std(0,unbiased=False).clamp_min(1e-5))
        if compress and i in GLOBAL_BLOCKS:
            z = (x-s["mean"])/s["scale"]
            _, _, basis = torch.pca_lowrank(z,q=64,center=False,niter=2)
            s.update(basis=basis,pca_scale=(z @ basis).std(0,unbiased=False).clamp_min(1e-5))
        stats.append(s)
    return stats


def mlp(width, hidden):
    return nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Dropout(.15),nn.Linear(hidden,10))


def fit_mlp(train,query,target,hidden):
    torch.manual_seed(91)
    model = mlp(train.shape[1],hidden).to(train.device)
    optim = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    for _ in range(40):
        for rows in torch.randperm(len(train),device=train.device).split(256):
            logits = model(train[rows])
            loss = nn.functional.binary_cross_entropy_with_logits(logits,target[rows])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    with torch.no_grad():
        values = decode(model.eval()(query).sigmoid(),True)
    return values,model.state_dict()


@torch.no_grad()
def predict_experiment(head, features, captions):
    if "projections" in head:
        return predict_head(head,suppress(features,head["projections"],head["strength"]))
    x = standardize_mlp(features,captions,head["mlp_stats"])
    weights = head["mlp_weights"]
    hidden = nn.functional.gelu(nn.functional.linear(x,weights["0.weight"],weights["0.bias"]))
    return decode(nn.functional.linear(hidden,weights["3.weight"],weights["3.bias"]).sigmoid(),True)


def read_data(use_audioverse):
    frames, globals_, windows, maps, branches = [], [], [], [], []
    for split in ("train","validation"):
        f,x = inputs(split,DEV)
        frames.append(f)
        globals_.append(x[0])
        windows.append(read_windows(split,f))
        with np.load(LOC/f"{split}_maps.npz") as data:
            np.testing.assert_array_equal(data["names"],f.wav_file_name)
            maps.append(data["maps"])
        row = [cache(split,f,META.parent/"wav"/split)]
        for path in (DEST/f"pe_{split}.npz",FINELAP/f"{split}.npz"):
            with np.load(path) as data:
                np.testing.assert_array_equal(data["names"],f.wav_file_name)
                np.testing.assert_array_equal(data["captions"],f.text)
                row.append(torch.from_numpy(data["features"]).to(DEV))
        if use_audioverse:
            with np.load(AUDIOVERSE/f"{split}.npz") as data:
                np.testing.assert_array_equal(data["names"],f.wav_file_name)
                np.testing.assert_array_equal(data["captions"],f.text)
                row.append(torch.from_numpy(with_products(data["features"])).to(DEV))
        branches.append(row)
    return frames,globals_,windows,maps,branches


def run(stages):
    RESULTS.mkdir(exist_ok=True)
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    frames, globals_, windows, maps, branches = read_data(any(s in AUDIOVERSE_GRIDS for s in stages))
    train, valid = frames
    model = XACLEBaselineModel(load_config("chkpt/trained_baseline_model/config.json")).to(DEV).eval()
    with torch.no_grad():
        lookup = encode_parts(model,[*train.text,*valid.text])
    del model
    target = torch.from_numpy(survival_targets(train)).to(DEV)
    aux = auxiliary_scores(DEST,train)
    halves = np.array([hashlib.sha256(s.encode()).digest()[1]%2 for s in train.text])
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    coverage = pd.read_csv(OUT/"selected.csv").set_index("fold").coverage
    laion = pd.read_csv(DEST/"human_weights.csv").set_index(["fold","branch"]).weight
    pe = pd.read_csv(DEST/"pe_weights.csv").set_index(["fold","branch"]).weight
    fine = pd.read_csv(FINELAP/"finelap_weights.csv").set_index(["fold","branch"]).weight
    frame = pd.read_csv(FINELAP/"finelap_predictions.csv")
    np.testing.assert_array_equal(frame.wav_file_name,valid.wav_file_name)

    def design(tr,split,va):
        raw = globals_[0][tr]
        unique = ~train.text[tr].duplicated().to_numpy()
        means = (raw[:,:768].mean(0).cpu().numpy(),
                 windows[0][tr].mean((0,1),dtype=np.float64).astype(np.float32),
                 raw[unique,768:1536].mean(0).cpu().numpy())
        a,b = [fold_features(frames[s][mask],[globals_[s][mask]],windows[s][mask],lookup,means,DEV)
               for s,mask in ((0,tr),(split,va))]
        af,bf,attention = train_attention(maps[0][tr],maps[split][va],target[tr],False,DEV)
        a.extend([af,*(branches[0][i][tr] for i in indices)])
        b.extend([bf,*(branches[split][i][va] for i in indices)])
        return a,b,attention,means

    for stage in stages:
        system = NAMES[stage]
        is_audioverse = stage in AUDIOVERSE_GRIDS
        indices = (3,1,2) if is_audioverse else (0,1,2)
        result_dir = AUDIOVERSE if is_audioverse else RESULTS
        grid = AUDIOVERSE_GRIDS.get(stage,(0.,.25,.50,.75) if stage=="source" else (32,64))
        records = []
        for fold,row in params.iterrows():
            keep = train.model_name.to_numpy()!=fold
            take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
            weights = [row.direction,coverage[fold],WEIGHT,WEIGHT,
                       laion.loc[(fold,"laion")],pe.loc[(fold,"pe")],fine.loc[(fold,"finelap")]]
            inner = np.zeros(len(grid))
            for half in (0,1):
                tr,val = keep & (halves!=half),keep & (halves==half)
                a,b,_,_ = design(tr,0,val)
                y = calibrated_targets(aux,train,target,tr)
                if stage=="source":
                    projections = nuisance_axes(a,*source_regressors(train[tr]))
                elif not is_audioverse:
                    torch.manual_seed(91)
                    stats = mlp_stats(a,train.text[tr],compress=stage=="mlp")
                    a = standardize_mlp(a,train.text[tr],stats)
                    b = standardize_mlp(b,train.text[val],stats)
                for j,v in enumerate(grid):
                    if stage=="source":
                        p,_,_ = fit(suppress(a,projections,v),suppress(b,projections,v),weights,y,row,True)
                    elif is_audioverse:
                        p,_,_ = fit(a,b,[*weights[:4],v,*weights[5:]],y,row,True)
                    else:
                        p,_ = fit_mlp(a,b,y,v)
                    inner[j] += spearmanr(train.average_score[val],p).statistic/2
            v = grid[int(inner.argmax())]
            records.append(dict(fold=fold,choice=v,**dict(zip(map(str,grid),inner))))
            a,b,attention,means = design(keep,1,take)
            y = calibrated_targets(aux,train,target,keep)
            if stage=="source":
                projections = nuisance_axes(a,*source_regressors(train[keep]))
                pred,head,_ = fit(suppress(a,projections,v),suppress(b,projections,v),weights,y,row,True)
                head.update(projections=projections,strength=v)
                if v==0:
                    name = "finelap_cv" if fold=="all" else "finelap_cv_heldout"
                    assert np.max(abs(pred-frame.loc[take,name]))<.01001
            elif is_audioverse:
                pred,head,_ = fit(a,b,[*weights[:4],v,*weights[5:]],y,row,True)
            else:
                torch.manual_seed(91)
                stats = mlp_stats(a,train.text[keep],compress=stage=="mlp")
                pred,state = fit_mlp(standardize_mlp(a,train.text[keep],stats),
                                     standardize_mlp(b,valid.text[take],stats),y,v)
                head = dict(mlp_stats=stats,mlp_weights=state)
            if fold=="all":
                head["attention"] = attention
                head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                replay = predict_head(head,b) if is_audioverse else predict_experiment(head,b,valid.text[take])
                assert np.max(abs(pred-replay))<.01001
                torch.save(head,result_dir/f"{system}.pt")
            name = system if fold=="all" else system+"_heldout"
            frame.loc[take,name] = pred
            print(stage,fold,v,spearmanr(valid.average_score[take],pred).statistic,flush=True)
        frame.to_csv(result_dir/f"{stage}_predictions.csv",index=False)
        pd.DataFrame(records).to_csv(result_dir/f"{stage}_selected.csv",index=False)
        report(frame,stage,["relate_cv","finelap_cv",system],result_dir)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages",nargs="+",choices=list(NAMES))
    run(parser.parse_args().stages)
