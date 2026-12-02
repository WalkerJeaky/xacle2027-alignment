"""Training-caption cross-validation of complementary acoustic features."""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import ClapModel, ClapProcessor

from check_laion_srcc import (BASE, META, TEMPORAL, OUT, LOC, WEIGHT, DEV, XACLEBaselineModel,
    cache, encode_parts, extract, fit, fold_features, inputs, load_config, predict_head, read_windows,
    report, survival_targets, train_attention, with_products)

DEST = OUT.parent/"external_ablation"
FINELAP = OUT.parent/"finelap"
GRID = (.03,.3,1.)


def prepare_captions():
    from check_preference_location import parts_for
    paths=[META/(s+"_average.csv") for s in ("train","validation","test")]
    paths.append(BASE.parent/"XACLE2027_evaluation_dataset/meta_data/evaluation.csv")
    texts=pd.concat([pd.read_csv(p,usecols=["text"]).text for p in paths]).unique()
    (DEST/"caption_parts.json").write_text(json.dumps({t:parts_for(t) for t in texts}),encoding="utf8")


def human_features(f,split):
    path=DEST/f"human_{split}.npz"
    if not path.exists():
        model=ClapModel.from_pretrained(DEST/"human",local_files_only=True).to(DEV).eval()
        processor=ClapProcessor.from_pretrained(DEST/"human",local_files_only=True)
        z=extract(f,META.parent/"wav"/split,model,processor)
        tmp=path.with_suffix(".partial.npz")
        np.savez(tmp,names=f.wav_file_name.to_numpy(dtype=str),features=z)
        tmp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(f.wav_file_name,z["names"])
        return torch.from_numpy(with_products(z["features"])).to(DEV)


def run(stage):
    os.chdir(BASE)
    os.environ["HF_HOME"]=str(BASE/"hf_cache")
    fs=[]; xs=[]; wins=[]; maps=[]; extra=[]
    use_finelap=stage in ("finelap","finelap_weight")
    auxiliary_stage=stage in ("relate","lighter") or use_finelap
    result_dir=FINELAP if use_finelap else DEST
    if auxiliary_stage:
        from relate_supervision import auxiliary_scores, calibrated_targets
        earlier=pd.read_csv(DEST/"pe_predictions.csv")
        base=max(("laion_cv","coarse_cv","pe_cv"),key=lambda c:spearmanr(earlier.average_score,earlier[c]).statistic)
        chosen_branch=base.removesuffix("_cv")
        if (stage=="lighter" or use_finelap) and chosen_branch!="pe":
            raise ValueError("This experiment requires the selected frame-level branch")
    for split in ("train","validation"):
        f,x=inputs(split,DEV)
        fs.append(f);xs.append(x);wins.append(read_windows(split,f))
        with np.load(LOC/f"{split}_maps.npz") as d:
            np.testing.assert_array_equal(d["names"],f.wav_file_name)
            maps.append(d["maps"])
        feat={"laion":cache(split,f,META.parent/"wav"/split)}
        if stage=="human":
            feat["human"]=human_features(f,split)
        elif stage=="pe" or chosen_branch!="laion":
            with np.load(DEST/f"pe_{split}.npz") as d:
                np.testing.assert_array_equal(d["names"],f.wav_file_name)
                feat["pe"]=torch.from_numpy(d["features"]).to(DEV)
                feat["coarse"]=torch.from_numpy(d["coarse"]).to(DEV)
        if use_finelap:
            with np.load(FINELAP/f"{split}.npz") as d:
                np.testing.assert_array_equal(d["names"],f.wav_file_name)
                np.testing.assert_array_equal(d["captions"],f.text)
                feat["finelap"]=torch.from_numpy(d["features"]).to(DEV)
                feat["finelap_clip"]=feat["finelap"][:,:3]
        extra.append(feat)
    cfg=load_config("chkpt/trained_baseline_model/config.json")
    model=XACLEBaselineModel(cfg).to(DEV).eval()
    with torch.no_grad(): lookup=encode_parts(model,list(fs[0].text)+list(fs[1].text))
    del model
    frame=pd.read_csv(OUT.parent/"laion_clap/predictions.csv")
    np.testing.assert_array_equal(frame.wav_file_name,fs[1].wav_file_name)
    target=torch.from_numpy(survival_targets(fs[0])).to(DEV)
    halves=np.array([hashlib.sha256(s.encode()).digest()[0]%2 for s in fs[0].text])
    params=pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights=pd.read_csv(OUT/"selected.csv").set_index("fold")
    chosen=[]
    if stage=="pe" or auxiliary_stage:
        previous=pd.read_csv(DEST/"human_weights.csv").set_index(["fold","branch"])
    if auxiliary_stage:
        aux=auxiliary_scores(DEST,fs[0])
        if stage=="relate": aux.to_csv(DEST/"relate_train_auxiliary.csv",index=False)
        pe_weights=pd.read_csv(DEST/"pe_weights.csv").set_index(["fold","branch"])
        frame=earlier.copy()
        if stage=="lighter" or use_finelap:
            path=FINELAP/"finelap_predictions.csv" if stage=="finelap_weight" else DEST/"relate_predictions.csv"
            frame=pd.read_csv(path)
            np.testing.assert_array_equal(frame.wav_file_name,fs[1].wav_file_name)
            # A separate caption hash partition leaves both calibration halves in each fitting fold.
            weight_halves=np.array([hashlib.sha256(s.encode()).digest()[1]%2 for s in fs[0].text])
    for fold,row in params.iterrows():
        keep=fs[0].model_name.to_numpy()!=fold
        take=np.ones(len(frame),bool) if fold=="all" else frame.model_name.to_numpy()==fold
        suffix="" if fold=="all" else "_heldout"
        ws=[row.direction,weights.loc[fold,"coverage"],WEIGHT,WEIGHT]
        def design(train_mask,qsplit,qmask):
            data=[(0,train_mask),(qsplit,qmask)]
            raw=xs[0][0][train_mask]
            first=~fs[0].text[train_mask].duplicated().to_numpy()
            means=(raw[:,:768].mean(0).cpu().numpy(),wins[0][train_mask].mean((0,1),dtype=np.float64).astype(np.float32),raw[first,768:1536].mean(0).cpu().numpy())
            a,b=[fold_features(fs[s][mask],[xs[s][0][mask]],wins[s][mask],lookup,means,DEV) for s,mask in data]
            af,bf,att=train_attention(maps[0][train_mask],maps[qsplit][qmask],target[train_mask],False,DEV)
            return [*a,af],[*b,bf],att,means
        if auxiliary_stage:
            groups=["laion"] if chosen_branch=="laion" else ["laion",chosen_branch]
            ws.append(float(previous.loc[(fold,"laion"),"weight"]))
            if len(groups)==2:
                ws.append(float(pe_weights.loc[(fold,chosen_branch),"weight"]))
            if use_finelap:
                grid=(.1,.2,.4) if stage=="finelap_weight" else (0.,.003,.01,.03,.1)
                branches=("finelap",) if stage=="finelap_weight" else ("finelap_clip","finelap")
                inner_srcc={branch:np.zeros(len(grid)) for branch in branches}
                for half in (0,1):
                    tr=keep & (weight_halves!=half)
                    val=keep & (weight_halves==half)
                    a,b,_,_=design(tr,0,val)
                    a.extend(extra[0][g][tr] for g in groups)
                    b.extend(extra[0][g][val] for g in groups)
                    y=calibrated_targets(aux,fs[0],target,tr)
                    for branch in branches:
                        aa=[*a,extra[0][branch][tr]]
                        bb=[*b,extra[0][branch][val]]
                        for j,w in enumerate(grid):
                            pred,_,_=fit(aa,bb,[*ws,w],y,row,True)
                            inner_srcc[branch][j]+=spearmanr(fs[0].average_score[val],pred).statistic/2
                a,b,att,means=design(keep,1,take)
                a.extend(extra[0][g][keep] for g in groups)
                b.extend(extra[1][g][take] for g in groups)
                y=calibrated_targets(aux,fs[0],target,keep)
                for branch in branches:
                    scores=inner_srcc[branch]
                    w=grid[np.argmax(scores)]
                    chosen.append(dict(fold=fold,branch=branch,weight=w,**dict(zip(map(str,grid),scores))))
                    aa=[*a,extra[0][branch][keep]]
                    bb=[*b,extra[1][branch][take]]
                    p,head,_=fit(aa,bb,[*ws,w],y,row,True)
                    name=(stage if stage=="finelap_weight" else branch)+"_cv"
                    frame.loc[take,name+suffix]=p
                    if fold=="all":
                        assert np.max(abs(p-predict_head(head,bb)))<.01001
                        head["attention"]=att
                        head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                        torch.save(head,result_dir/f"{name}.pt")
                    print(fold,name,w,spearmanr(frame.average_score[take],p).statistic,flush=True)
                continue
            if stage=="lighter":
                grid=(.03,.01,.003,.001)
                inner_srcc=np.zeros(len(grid))
                for half in (0,1):
                    tr=keep & (weight_halves!=half)
                    val=keep & (weight_halves==half)
                    a,b,_,_=design(tr,0,val)
                    a.extend(extra[0][g][tr] for g in groups)
                    b.extend(extra[0][g][val] for g in groups)
                    y=calibrated_targets(aux,fs[0],target,tr)
                    for j,w in enumerate(grid):
                        pred,_,_=fit(a,b,[*ws[:-1],w],y,row,True)
                        inner_srcc[j]+=spearmanr(fs[0].average_score[val],pred).statistic/2
                ws[-1]=grid[np.argmax(inner_srcc)]
                chosen.append(dict(fold=fold,weight=ws[-1],**dict(zip(map(str,grid),inner_srcc))))
            a,b,att,means=design(keep,1,take)
            a.extend(extra[0][g][keep] for g in groups)
            b.extend(extra[1][g][take] for g in groups)
            target_aux=calibrated_targets(aux,fs[0],target,keep)
            p,head,_=fit(a,b,ws,target_aux,row,True)
            frame.loc[take,stage+"_cv"+suffix]=p
            if fold=="all":
                assert np.max(abs(p-predict_head(head,b)))<.01001
                head["attention"]=att
                head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                torch.save(head,DEST/(stage+"_cv.pt"))
            print(fold,base,stage,ws[-1],spearmanr(frame.average_score[take],p).statistic,flush=True)
            continue
        branches=("laion","human") if stage=="human" else ("coarse","pe")
        candidates={s:np.zeros(len(GRID)) for s in branches}
        for half in (0,1):
            inner=keep&(halves!=half); test=keep&(halves==half)
            a,b,_,_=design(inner,0,test)
            for branch in branches:
                for idx,w in enumerate(GRID):
                    ew=[];train_extra=[];query_extra=[]
                    if stage=="pe":
                        ew=[float(previous.loc[(fold,"laion"),"weight"])]
                        train_extra=[extra[0]["laion"][inner]]; query_extra=[extra[0]["laion"][test]]
                    p,_,_=fit([*a,*train_extra,extra[0][branch][inner]],[*b,*query_extra,extra[0][branch][test]],[*ws,*ew,w],target[inner],row,True)
                    candidates[branch][idx]+=spearmanr(fs[0].average_score[test],p).statistic/2
        a,b,att,means=design(keep,1,take)
        for branch in branches:
            w=GRID[np.argmax(candidates[branch])]
            chosen.append(dict(fold=fold,branch=branch,weight=w,**dict(zip(map(str,GRID),candidates[branch]))))
            train_extra=[];query_extra=[];ew=[]
            if stage=="pe":
                train_extra=[extra[0]["laion"][keep]];query_extra=[extra[1]["laion"][take]]
                ew=[float(previous.loc[(fold,"laion"),"weight"])]
            aa=[*a,*train_extra,extra[0][branch][keep]];bb=[*b,*query_extra,extra[1][branch][take]]
            p,head,_=fit(aa,bb,[*ws,*ew,w],target[keep],row,True)
            frame.loc[take,branch+"_cv"+suffix]=p
            if fold=="all":
                assert np.max(abs(p-predict_head(head,bb)))<.01001
                head["attention"]=att
                head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                torch.save(head,DEST/f"{branch}_cv.pt")
            print(fold,branch,w,spearmanr(frame.average_score[take],p).statistic,flush=True)
    if stage=="pe":
        earlier=pd.read_csv(DEST/"human_predictions.csv")
        for c in ("laion_cv","laion_cv_heldout"):frame[c]=earlier[c]
    frame.to_csv(result_dir/f"{stage}_predictions.csv",index=False)
    if chosen: pd.DataFrame(chosen).to_csv(result_dir/f"{stage}_weights.csv",index=False)
    names=["joint","laion_cv","human_cv"] if stage=="human" else ["laion_cv","coarse_cv","pe_cv"]
    if stage=="relate":
        names=["joint",base,"relate_cv"]
    if stage=="lighter":
        names=["pe_cv","relate_cv","lighter_cv"]
    if stage=="finelap":
        names=["relate_cv","finelap_clip_cv","finelap_cv"]
    if stage=="finelap_weight":
        names=["relate_cv","finelap_cv","finelap_weight_cv"]
    report(frame,stage,names,result_dir)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["parts","human","pe","relate","lighter","finelap","finelap_weight"])
    stage=parser.parse_args().stage
    if stage=="parts": prepare_captions()
    else: run(stage)
