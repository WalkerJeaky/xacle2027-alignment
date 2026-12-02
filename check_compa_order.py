"""Compare FineLAP clip and ordered-frame scores on published CompA-Order pairs."""
import argparse
import hashlib
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from extract_finelap import ROOT, extract_audio, load_model

DEST = ROOT / "results/compa_order"
FORWARD = re.compile(r"\s+(?:followed by|succeeded by|preceding|precedes|preluding|before|concludes with|then)\s+", re.I)
REVERSE = re.compile(r"\s+after\s+", re.I)


def order_parts(caption):
    caption = caption.strip(" .")
    forward = FORWARD.split(caption)
    if len(forward) == 2 and all(forward):
        return tuple(forward)
    reversed_ = REVERSE.split(caption)
    if len(reversed_) == 2 and all(reversed_):
        return tuple(reversed(reversed_))
    return ()


def load_cases():
    with ZipFile(DEST / "CompA-order.zip") as archive:
        table = pd.read_csv(archive.open("CompA_order_benchmark.csv"))
        paths = DEST / "wav"
        paths.mkdir(exist_ok=True)
        names = set(table.pair_file) | set(table.reversed_pair_file)
        for name in names:
            assert Path(name).name == name and name.lower().endswith(".wav")
            member = "CompA_order_files/" + name
            output = paths / name
            if output.exists() and output.stat().st_size == archive.getinfo(member).file_size:
                continue
            tmp = output.with_suffix(".partial")
            with archive.open(member) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(output)
    table["case_id"] = np.arange(len(table))
    return table, paths


def row_input(table, limit):
    if limit is not None:
        use = sorted(table.case_id, key=lambda idx: hashlib.sha256(str(idx).encode()).digest())[:limit]
        table = table.loc[table.case_id.isin(use)]
    rows = []
    for case in table.itertuples(index=False):
        for i, audio in enumerate((case.pair_file, case.reversed_pair_file)):
            for j, caption in enumerate((case.pair_caption, case.reversed_pair_caption)):
                rows.append((case.case_id, i, j, audio, caption))
    return pd.DataFrame(rows, columns=["case_id","audio_index","text_index","wav_file_name","text"])


def pair_metrics(frame, column, groups):
    rows = frame.loc[frame.case_id.isin(groups)].sort_values(["case_id","audio_index","text_index"])
    assert (rows.groupby("case_id").size() == 4).all()
    v = rows[column].to_numpy().reshape(-1,2,2)
    both_text = (v[:,0,0] > v[:,0,1]) & (v[:,1,1] > v[:,1,0])
    both_audio = (v[:,0,0] > v[:,1,0]) & (v[:,1,1] > v[:,0,1])
    cross = v[:,0,0] + v[:,1,1] - v[:,0,1] - v[:,1,0]
    return dict(pairs=len(v), text=both_text.mean(), audio=both_audio.mean(),
                group=(both_text & both_audio).mean(),
                opposite_order_advantage=(np.sign(cross).mean()+1)/2)


@torch.inference_mode()
def run(device, limit):
    table, paths = load_cases()
    frame = row_input(table, limit)
    model = load_model(device)
    parts = {text:order_parts(text) for text in frame.text.unique()}
    strings = list(dict.fromkeys(s for text, phrases in parts.items() for s in (text, *phrases)))
    query = {}
    for start in range(0,len(strings),32):
        batch = strings[start:start+32]
        query.update(zip(batch,model.get_global_text_embeds(batch)))
    audio_features = {}
    names = frame.wav_file_name.unique()
    for start in range(0,len(names),4):
        batch = names[start:start+4]
        clips, dense = extract_audio(model,[str(paths / name) for name in batch])
        for name, clip, tokens in zip(batch,clips,dense):
            info = sf.info(paths/name)
            samples = round(info.frames*16000/info.samplerate)
            n = min(64,max(1,(samples-400)//160//16+1))
            audio_features[name] = clip,tokens[:n]
        if start%80==0:
            print("audio",start+len(batch),"/",len(names),flush=True)
    rows = []
    for row in frame.itertuples(index=False):
        clip, tokens = audio_features[row.wav_file_name]
        global_score = clip @ query[row.text]
        local = ordered = np.nan
        if len(tokens) > 1 and parts[row.text]:
            a,b = torch.stack([query[x] for x in parts[row.text]]) @ tokens.T
            both = (a[:,None]+b[None,:])/2
            local = both.max().item()
            admissible = torch.ones_like(both,dtype=torch.bool).triu(1)
            ordered = both.masked_fill(~admissible,-torch.inf).max().item()
        rows.append((global_score.item(), local, ordered))
    cols = ["clip","unordered","ordered"]
    frame[cols] = rows
    good = frame.groupby("case_id").ordered.apply(lambda s:s.notna().all())
    common = good.index[good]
    assert len(common)
    summary = pd.DataFrame([dict(score="clip_all",**pair_metrics(frame,"clip",good.index)),
                            *(dict(score=name,**pair_metrics(frame,name,common)) for name in cols)])
    tag = "_smoke" if limit is not None else ""
    frame.to_csv(DEST/f"finelap_scores{tag}.csv",index=False)
    summary.to_csv(DEST/f"finelap_metrics{tag}.csv",index=False)
    print(summary.to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    run(args.device,args.limit)

