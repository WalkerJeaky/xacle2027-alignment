"""Check audio-to-text retrieval against natural training clips before the ordinal head."""
import numpy as np
import torch
from torch.nn.functional import normalize

from check_caption_competition import caption_keys


def audio_caption_bank(features, frame, index):
    keep=frame.model_name.eq("audiocaps").to_numpy()
    assert keep.any() and frame.wav_file_name.is_unique
    values=features[keep]
    width=(values.shape[1]-1)//3
    return dict(index=index, captions=caption_keys(frame.text[keep]).tolist(),
                audio=normalize(values[:,:width]), text=normalize(values[:,width:2*width]))


def retrieval_reliability(values):
    signal=values[:,3:]
    return dict(center=values.mean(0), scale=signal.std(0,unbiased=False).clamp_min(1e-6))


def apply_reliability(values, confidence):
    centered=values-confidence["center"]
    trust=.25+.75*(centered[:,3:]/confidence["scale"]).mean(1,keepdim=True).sigmoid()
    return centered[:,:3]*trust


def retrieved_scores(features, captions, bank, include_confidence=False, return_neighbors=False):
    keys=caption_keys(captions)
    bank_keys=np.asarray(bank["captions"])
    width=bank["audio"].shape[1]
    features=features[:,:2*width]
    rows=[]
    neighbors_by_batch=[]
    confidence=bank.get("confidence")
    for i in range(0,len(features),128):
        x=features[i:i+128]
        mute=torch.as_tensor(keys[i:i+len(x),None]==bank_keys[None],device=x.device)
        auditory=normalize(x[:,:width])@bank["audio"].T
        auditory.masked_fill_(mute,-torch.inf)
        similarity, indices=auditory.topk(16)
        if return_neighbors:
            neighbors_by_batch.append(indices)
        target=normalize(x[:,width:])
        neighbors=bank["text"][indices]
        agreement=(target[:,None]*neighbors).sum(-1)
        weights=(20*similarity).softmax(1)
        signals=[(weights*agreement).sum(1),agreement[:,0],agreement.amax(1)]
        if include_confidence or confidence is not None:
            signals.extend((similarity[:,0],neighbors.mean(1).norm(dim=1)))
        rows.append(torch.stack(signals,1))
    scores=torch.cat(rows)
    assert torch.isfinite(scores).all()
    scores = scores if confidence is None else apply_reliability(scores,confidence)
    if return_neighbors:
        return scores, torch.cat(neighbors_by_batch)
    return scores

