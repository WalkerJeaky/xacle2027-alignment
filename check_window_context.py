"""Score four time regions from contextualized full-clip M2D tokens."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from alignment_ridge import load_split
from check_short_events import summarize
from event_coverage import phrase_features
from experiment import BASE, XACLEBaselineModel, load_config
from fit_event_coverage import OUT, TEMPORAL, fit_fold, inputs
from temporal_alignment import infer, local_features
from temporal_audio import clauses
from datasets.xacle_baseline_dataset import get_infdataset

FOLDER = OUT.parent / "window_context"


def regions(model,wavs):
    encoder = model.encoder.encoder
    spec = encoder.to_normalized_feature(wavs.reshape(len(wavs),-1))
    assert spec.shape[-1] <= encoder.cfg.input_size[1]
    tokens = encoder.encode_lms(spec)
    batch,_,dim = tokens.shape
    grid = tokens.reshape(batch,encoder.backbone.grid_size()[0],-1,dim)
    # Token centers define non-overlapping regions with equal duration.
    step = encoder.backbone.patch_size()[1]
    quarter = ((torch.arange(grid.shape[2],device=tokens.device)+.5)*step*4/spec.shape[-1]).long().clamp_max(3)
    proj = encoder.backbone.audio_proj
    assert hasattr(proj,"dont_average")
    audio = torch.stack([normalize(proj(grid[:,:,quarter==q].reshape(batch,-1,dim)).float())
                         for q in range(4)],dim=1)
    return audio,normalize(proj(tokens).float())


def order_scores(model,audio,captions):
    pairs = [(i,pair) for i,c in enumerate(captions) if (pair:=clauses(c))]
    scores = audio.new_zeros(len(captions),4,2)
    marked = torch.zeros(len(captions),device=audio.device,dtype=torch.bool)
    if pairs:
        ids,parts = zip(*pairs)
        emb = normalize(model.encoder.encode_text([p for pair in parts for p in pair]).float()).reshape(len(ids),2,-1)
        scores[list(ids)] = audio[list(ids)] @ emb.transpose(1,2)
        marked[list(ids)] = True
    return scores,marked


@torch.inference_mode()
def extract():
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    for split in ("train","validation"):
        target = FOLDER/f"{split}.npz"
        if target.exists():
            continue
        frame,full = load_split(split)
        dataset = get_infdataset(cfg[split+"_list"],Path(cfg["wav_dir"])/split,cfg["max_len"],cfg["m2d_clap"]["sample_rate"])
        np.testing.assert_array_equal(frame.wav_file_name,dataset.df.wav_file_name)
        windows,orders = [],[]
        n = 0
        for batch in DataLoader(dataset,batch_size=8,collate_fn=dataset.collate_fn):
            audio,whole = regions(model,batch["wavs"].to(cfg["device"]))
            stop = n+len(audio)
            assert np.min(np.sum(whole.cpu().numpy()*full[n:stop,:768],axis=1))>.9999
            score,marked = order_scores(model,audio,batch["captions"])
            window = audio.cpu().numpy()
            orders.append(local_features(window,full[n:stop,768:],score.cpu().numpy(),marked.cpu().numpy())[2])
            windows.append(window)
            n = stop
            if n%1000==0: print(split,n,flush=True)
        assert n==len(frame)
        events = phrase_features(model,frame.text,full[:,:768],np.concatenate(windows))
        order = np.concatenate(orders)
        assert np.isfinite(order).all() and np.isfinite(events).all()
        tmp = FOLDER/f"{split}.partial.npz"
        np.savez(tmp,names=frame.wav_file_name.to_numpy(dtype=str),order=order,events=events)
        tmp.replace(target)


@torch.inference_mode()
def main():
    FOLDER.mkdir(exist_ok=True)
    extract()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train,x = inputs("train",device)
    valid,v = inputs("validation",device)
    context = []
    for split,f in (("train",train),("validation",valid)):
        with np.load(FOLDER/f"{split}.npz") as data:
            np.testing.assert_array_equal(data["names"],f.wav_file_name)
            context.append([torch.from_numpy(data[k]).to(device) for k in ("order","events")])
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    frame = pd.read_csv(OUT/"predictions.csv").rename(columns={"coverage":"reference","coverage_heldout":"reference_heldout"})
    np.testing.assert_array_equal(frame.wav_file_name,valid.wav_file_name)
    rows = []
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        suffix = "" if fold=="all" else "_heldout"
        truth = valid.average_score[take]
        r = dict(fold=fold,reference=spearmanr(truth,frame.loc[take,"reference"+suffix]).statistic)
        y = torch.as_tensor(train.average_score[keep].to_numpy(),dtype=torch.float32,device=device)
        for name in ("order_only","both"):
            tx = [x[0],context[0][0],x[2] if name=="order_only" else context[0][1]]
            vx = [v[0],context[1][0],v[2] if name=="order_only" else context[1][1]]
            query = [z[take] for z in vx]
            preds,heads,_ = fit_fold([z[keep] for z in tx],query,y,row,weights.loc[fold])
            pred = preds["coverage"]
            frame.loc[take,name+suffix] = pred
            r[name] = spearmanr(truth,pred).statistic
            if fold=="all":
                head = heads["coverage"]
                assert np.max(np.abs(infer(head,query[0],query[1:])-pred))<.01001
                torch.save(head,FOLDER/f"{name}.pt")
            del heads
        rows.append(r)
        print(r,flush=True)
    pd.DataFrame(rows).to_csv(FOLDER/"comparison.csv",index=False)
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    write_slices(frame)
    summarize(frame,params.drop("all").index,("reference","order_only","both"),FOLDER)


def write_slices(frame):
    slices = []
    for label,mask in (("ordered_captions",frame.has_order),("multiple_phrases",frame.eligible),
                       ("neither",~frame.has_order & ~frame.eligible)):
        group = frame.loc[mask]
        slices.append(dict(subset=label,n=len(group),**{
            name:spearmanr(group.average_score,group[name]).statistic for name in ("reference","order_only","both")}))
    pd.DataFrame(slices).to_csv(FOLDER/"slices.csv",index=False)


if __name__=="__main__":
    main()
