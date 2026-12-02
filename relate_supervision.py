"""Use independent event inclusion/order judgments for matched training items only."""
import hashlib
import re

import numpy as np
import pandas as pd


def auxiliary_scores(folder,train):
    keys=["wavname","text"]
    rel=pd.read_csv(folder/"REL.csv")
    rel=rel[(rel["in RELATE dataset"]=="train") & ~rel["anchor label"]]
    verified=pd.read_csv(folder/"relate_audio_audit.csv")
    full=pd.read_csv(folder/"relate_full_checks.csv")
    verified=verified.merge(full,on=keys,how="left",validate="1:1")
    verified.loc[verified.full_corr>=.99,"matches"]=verified.best_match
    verified=verified[(verified.evidence!="unresolved") | (verified.full_corr>=.99)]
    matched=rel[keys].drop_duplicates().merge(verified,on=keys,validate="1:1")
    assert len(matched)==2862 and matched.matches.str.startswith("train/").all()
    matched["wav_file_name"]=matched.matches.str.removeprefix("train/")
    assert matched.wav_file_name.is_unique
    matched=matched.merge(train[["wav_file_name","text"]],on=["wav_file_name","text"],validate="1:1")
    assert len(matched)==2862
    for label in ("IS","OS"):
        ratings=pd.read_csv(folder/(label+".csv"))
        anchors=ratings[ratings["anchor label"]].groupby("listener_id").score.mean()
        scores=ratings[~ratings["anchor label"] & ratings.listener_id.isin(anchors[anchors<2].index)]
        scores=scores.merge(matched[keys],on=keys,validate="m:1")
        if label=="OS":
            # A zero can also mean that the description specified no order.
            scores=scores[scores.text.str.contains(r"\b(?:before|after|then|followed by)\b",flags=re.I)]
        value=scores.groupby(keys).score.mean().rename(label)
        matched=matched.join(value,on=keys)
    return train[["wav_file_name"]].merge(matched[["wav_file_name","IS","OS"]],
                                          on="wav_file_name",how="left",validate="1:1")


def calibrated_targets(score_table,train,target,keep):
    # Predictions of each threshold from auxiliary judgments use other captions only.
    score=score_table[["IS","OS"]].to_numpy(dtype=np.float64)/10
    score=score[keep]
    group=np.array([hashlib.sha256(s.encode()).digest()[0]%2 for s in train.text[keep]])
    y=target[keep].cpu().numpy()
    result=y.copy()
    for has_order in (False,True):
        valid=np.isfinite(score[:,0]) & (np.isfinite(score[:,1])==has_order)
        cols=score[:,:2 if has_order else 1]
        x=np.column_stack((np.ones(len(y)),cols,cols**2))
        for fold in (0,1):
            fit=valid & (group!=fold)
            test=valid & (group==fold)
            if fit.sum()<20 or not test.any(): continue
            weights=np.linalg.lstsq(x[fit],y[fit],rcond=None)[0]
            aux=np.minimum.accumulate(np.clip(x[test]@weights,0,1),axis=1)
            result[test]=.75*y[test]+.25*aux
    return target.new_tensor(result)
