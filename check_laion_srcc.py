"""Compare encoders on identical full-clip heads and add LAION features to one ordinal head."""
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from transformers import ClapModel, ClapProcessor

from check_preference_location import FOLDER as LOC, train_attention, report
from check_three_routes import (BASE, META, OUT, TEMPORAL, WEIGHT, XACLEBaselineModel,
    encode_parts, fit, fold_features, inputs, load_config, predict_head, read_windows, survival_targets)
from match_features import with_products

FOLDER = OUT.parent / "laion_clap"
CHECKPOINT = FOLDER / "checkpoint"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def extract(frame, directory, model, processor):
    # Use the first ten seconds of each clip, with the checkpoint's repeat-and-pad for short clips.
    unique = frame.text.unique().tolist()
    text = {}
    for start in range(0,len(unique),32):
        batch = unique[start:start+32]
        tokens = processor.tokenizer(batch,padding=True,truncation=True,max_length=77,return_tensors="pt")
        z = model.get_text_features(**tokens.to(DEV)).cpu().numpy()
        text.update(zip(batch,z))
    resample = torchaudio.transforms.Resample(16000,48000).to(DEV)
    fused = model.config.audio_config.enable_fusion
    filters = processor.feature_extractor.mel_filters if fused else processor.feature_extractor.mel_filters_slaney
    filt = torch.as_tensor(filters,device=DEV,dtype=torch.float32)
    window = torch.hann_window(1024,device=DEV)
    chunks = []
    for start in range(0,len(frame),8):
        sounds = []
        for name in frame.wav_file_name.iloc[start:start+8]:
            wave,rate = sf.read(directory/name,frames=160000,dtype="float32")
            assert rate==16000 and wave.ndim==1 and len(wave)>0
            y = resample(torch.from_numpy(wave).to(DEV))
            y = y.repeat(480000//len(y))
            sounds.append(torch.nn.functional.pad(y,(0,480000-len(y))))
        spec = torch.stft(torch.stack(sounds),1024,hop_length=480,window=window,return_complex=True)
        mel = 10*(spec.abs().square().transpose(1,2) @ filt).clamp_min(1e-10).log10()
        if start==0:
            ref = processor.feature_extractor([sounds[0].cpu().numpy()],sampling_rate=48000,return_tensors="pt")
            reference = model.get_audio_features(**ref.to(DEV))
        features = mel[:,None]
        longer = None
        if fused:
            features = features.repeat(1,4,1,1)
            longer = torch.ones((len(features),1),dtype=torch.bool,device=DEV)
        emb = model.get_audio_features(input_features=features,is_longer=longer)
        if start==0:
            assert torch.nn.functional.cosine_similarity(reference,emb[:1]).item()>.9999
        chunks.append(emb.cpu().numpy())
        if (start+8)%1000==0: print("audio",start+8,flush=True)
    result = np.column_stack([np.concatenate(chunks),np.stack([text[s] for s in frame.text])])
    assert np.isfinite(result).all() and len(result)==len(frame)
    return result


def encode_manifest(frame,directory):
    model = ClapModel.from_pretrained(CHECKPOINT,local_files_only=True).to(DEV).eval()
    processor = ClapProcessor.from_pretrained(CHECKPOINT,local_files_only=True)
    return extract(frame,directory,model,processor)


def cache(split,frame,directory):
    path = FOLDER/f"{split}.npz"
    if not path.exists():
        values = encode_manifest(frame,directory)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp,names=frame.wav_file_name.to_numpy(dtype=str),features=values)
        tmp.replace(path)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["names"],frame.wav_file_name)
        return torch.from_numpy(with_products(saved["features"])).to(DEV)


def run():
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE/"hf_cache")
    train,x = inputs("train",DEV)
    valid,v = inputs("validation",DEV)
    la,lv = [cache(s,f,META.parent/"wav"/s) for s,f in (("train",train),("validation",valid))]
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    m = XACLEBaselineModel(cfg).to(DEV).eval()
    with torch.no_grad():
        lookup = encode_parts(m,list(train.text)+list(valid.text))
    del m
    wt,wv = read_windows("train",train),read_windows("validation",valid)
    maps = []
    for split,f in (("train",train),("validation",valid)):
        with np.load(LOC/f"{split}_maps.npz") as d:
            np.testing.assert_array_equal(d["names"],f.wav_file_name)
            maps.append(d["maps"])
    target = survival_targets(train)
    params = pd.read_csv(TEMPORAL/"selected.csv").set_index("fold")
    weights = pd.read_csv(OUT/"selected.csv").set_index("fold")
    frame = pd.read_csv(LOC/"location.csv")
    np.testing.assert_array_equal(frame.wav_file_name,valid.wav_file_name)
    for fold,row in params.iterrows():
        keep = train.model_name.to_numpy()!=fold
        take = np.ones(len(valid),bool) if fold=="all" else valid.model_name.to_numpy()==fold
        suffix = "" if fold=="all" else "_heldout"
        tx,vx = [z[keep] for z in x],[z[take] for z in v]
        first = ~train.text[keep].duplicated().to_numpy()
        means = (tx[0][:,:768].mean(0).cpu().numpy(),wt[keep].mean((0,1),dtype=np.float64).astype(np.float32),
                 tx[0][first,768:1536].mean(0).cpu().numpy())
        tr,va = [fold_features(f,z,w,lookup,means,DEV) for f,z,w in
                 ((train[keep],tx,wt[keep]),(valid[take],vx,wv[take]))]
        y = torch.from_numpy(target[keep]).to(DEV)
        af,bf,attn = train_attention(maps[0][keep],maps[1][take],y,False,DEV)
        tr.append(af)
        va.append(bf)
        strengths = [row.direction,weights.loc[fold,"coverage"],WEIGHT,WEIGHT]
        for name,a,b,w in (("m2d_clip",[tx[0]],[vx[0]],[]),("laion_clip",[la[keep]],[lv[take]],[]),
                            ("replay",tr,va,strengths),
                            ("joint",[*tr,la[keep]],[*va,lv[take]],[*strengths,.03])):
            pred,head,_ = fit(a,b,w,y,row,True)
            if name=="replay":
                assert np.max(np.abs(pred-frame.loc[take,"aligned"+suffix]))<.01001
                continue
            frame.loc[take,name+suffix] = pred
            if fold=="all":
                assert np.max(np.abs(pred-predict_head(head,b)))<.01001
                if name=="joint":
                    head["attention"] = attn
                    head.update({k:torch.from_numpy(m) for k,m in zip(("audio_mean","window_mean","text_mean"),means)})
                torch.save(head,FOLDER/f"{name}.pt")
        print("scored",fold,flush=True)
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    report(frame,"encoder",["m2d_clip","laion_clip","aligned"],FOLDER)
    report(frame,"joint",["aligned","laion_clip","joint"],FOLDER)


if __name__=="__main__":
    run()
