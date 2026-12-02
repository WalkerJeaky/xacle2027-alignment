"""Compare unresolved RELATE files against full local waveforms with the same caption and source."""
import io
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

from read_relate_directory import root, fetch

from pathlib import Path
data=Path("baseline/datasets/XACLE_Challenge_2027_development_dataset")
audit=pd.read_csv(root/"relate_audio_audit.csv")
local=pd.concat([pd.read_csv(data/"meta_data"/(split+"_average.csv")).assign(split=split)
                 for split in ("train","validation")],ignore_index=True)
groups=local.groupby(["text","model_name"]).indices
directory=zipfile.ZipFile(root/"relate_directory.zip")


def verify(row):
    info=directory.getinfo("wav"+row.wavname)
    off=info.header_offset
    part=root/"relate.part"
    size=info.compress_size+512
    if part.exists() and off+size<=part.stat().st_size:
        with part.open("rb") as stream:
            stream.seek(off)
            raw=stream.read(size)
    else:
        raw=fetch(off,off+size-1)
    assert raw[:4]==b"PK\x03\x04"
    start=30+sum(struct.unpack_from("<HH",raw,26))
    wav=zlib.decompress(raw[start:start+info.compress_size],-15)
    assert zlib.crc32(wav)==info.CRC
    external,sr=sf.read(io.BytesIO(wav),dtype="float32")
    scores=[]
    for j in groups[(row.text,row.wavname.split("/")[1])]:
        clip=local.iloc[j]
        target,rate=sf.read(data/"wav"/clip.split/clip.wav_file_name,dtype="float32")
        assert rate==sr
        n=min(len(target),len(external))
        corr=np.corrcoef(target[:n],external[:n])[0,1]
        scores.append((float(corr),clip.split+"/"+clip.wav_file_name))
    corr,match=max(scores)
    return row.wavname,row.text,corr,match


if __name__=="__main__":
    pending=audit[audit.evidence=="unresolved"]
    with ThreadPoolExecutor(6) as pool:
        out=list(pool.map(verify,pending.itertuples(index=False)))
    pd.DataFrame(out,columns=["wavname","text","full_corr","best_match"]).to_csv(
        root/"relate_full_checks.csv",index=False)
    print(len(out),min(r[2] for r in out),sum(r[2]>=.99 for r in out))
