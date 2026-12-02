"""Compare raw, centered and regularized whitened CLAP cosine on frozen features."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn.functional import cosine_similarity

from check_short_events import summarize
from fit_event_coverage import OUT, TEMPORAL, fit_fold, inputs
from temporal_alignment import infer

FOLDER = OUT.parent / "cosine_geometry"
WEIGHT = .03


def geometry(x, first_caption):
    audio = x[:, :768]
    text = x[first_caption, 768:1536]
    am, tm = audio.mean(0), text.mean(0)
    audio, text = audio-am, text-tm
    covariance = (audio.T @ audio / len(audio) + text.T @ text / len(text)) / 2
    values, vectors = torch.linalg.eigh(covariance.double())
    # Pool both modalities in the same coordinate system; regularize small eigenvalues.
    transform = (vectors * (values.clamp_min(0) + values.mean()).rsqrt()).float()
    return am, tm, transform


def similarity(x, mode, am, tm, transform):
    audio, text = x[:, :768], x[:, 768:1536]
    if mode != "raw":
        audio, text = audio-am, text-tm
    if mode == "whitened":
        audio, text = audio @ transform, text @ transform
    return cosine_similarity(audio, text)[:, None]


@torch.inference_mode()
def main():
    FOLDER.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, x = inputs("train", device)
    valid, v = inputs("validation", device)
    old = pd.read_csv(OUT / "predictions.csv")
    np.testing.assert_array_equal(valid.wav_file_name, old.wav_file_name)
    frame = old[["wav_file_name","text","model_name","average_score","coverage","coverage_heldout"]].rename(
        columns={"coverage":"reference","coverage_heldout":"reference_heldout"})
    params = pd.read_csv(TEMPORAL / "selected.csv").set_index("fold")
    weights = pd.read_csv(OUT / "selected.csv").set_index("fold")
    rows = []
    for fold, row in params.iterrows():
        keep = train.model_name.to_numpy() != fold
        take = np.ones(len(valid), bool) if fold == "all" else valid.model_name.to_numpy() == fold
        suffix = "" if fold == "all" else "_heldout"
        tx, vx = [z[keep] for z in x], [z[take] for z in v]
        y = torch.as_tensor(train.average_score[keep].to_numpy(), dtype=torch.float32, device=device)
        geom = geometry(tx[0], ~train.text[keep].duplicated().to_numpy())
        truth = valid.average_score[take]
        stats = dict(fold=fold,reference=spearmanr(truth,frame.loc[take,"reference"+suffix]).statistic)
        for mode in ("raw","centered","whitened"):
            a,b = [similarity(z[0],mode,*geom) for z in (tx,vx)]
            if mode == "raw":
                torch.testing.assert_close(b[:,0],vx[0][:,1536],atol=1e-5,rtol=1e-5)
            pred,heads,_ = fit_fold(tx,vx,y,row,weights.loc[fold],(a,b,WEIGHT))
            p = pred["coverage"]
            frame.loc[take,mode+suffix] = p
            stats[mode] = spearmanr(truth,p).statistic
            if fold == "all":
                head = heads["coverage"]
                replay = infer(head,vx[0],[*vx[1:],b])
                assert np.max(np.abs(replay-p)) < .01001
                head.update(mode=mode,audio_mean=geom[0],text_mean=geom[1],transform=geom[2])
                torch.save(head,FOLDER / f"{mode}.pt")
            del heads
        rows.append(stats)
        print(stats,flush=True)
    pd.DataFrame(rows).to_csv(FOLDER/"comparison.csv",index=False)
    frame.to_csv(FOLDER/"predictions.csv",index=False)
    for control in ("reference","raw"):
        dest = FOLDER / control
        dest.mkdir(exist_ok=True)
        summarize(frame,params.drop("all").index,(control,"centered","whitened"),dest)


if __name__ == "__main__":
    main()
