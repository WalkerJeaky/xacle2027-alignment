import concurrent.futures as cf, zipfile, hashlib, struct,zlib,io
import numpy as np,pandas as pd,soundfile as sf
from pathlib import Path
from read_relate_directory import fetch,root
d=Path('baseline/datasets/XACLE_Challenge_2027_development_dataset')
z=zipfile.ZipFile(root/'relate_directory.zip')
r=pd.read_csv(root/'REL.csv').query("`in RELATE dataset`=='train'")
pairs=r[['wavname','text']].drop_duplicates()
frames=[];crc={}
for s in ('train','validation'):
 f=pd.read_csv(d/'meta_data'/f'{s}_average.csv');f['split']=s;frames.append(f)
 for n in f.wav_file_name:
  k=zlib.crc32((d/'wav'/s/n).read_bytes());crc.setdefault(k,[]).append((s,n))
f=pd.concat(frames);idx=f.groupby(['text','model_name']).indices
def audit(item):
 wav,text=item
 info=z.getinfo('wav'+wav);src=wav.split('/')[1]
 hits=crc.get(info.CRC,[])
 if hits:return (wav,text,'archive_crc_and_size' if any((d/'wav'/s/n).stat().st_size==info.file_size for s,n in hits) else 'crc_only',','.join(s+'/'+n for s,n in hits),1.)
 off=info.header_offset
 cache=root/'prefixes';cache.mkdir(exist_ok=True)
 path=cache/(hashlib.sha256(wav.encode()).hexdigest()+'.bin')
 if path.exists():v=path.read_bytes()
 else:
  b=fetch(off,off+8191);fields=struct.unpack_from('<I5H3I2H',b)
  v=zlib.decompressobj(-15).decompress(b[30+sum(fields[-2:]):]);path.write_bytes(v)
 a,sr=sf.read(io.BytesIO(v),dtype='float32');assert sr==16000
 scores=[]
 for j in idx.get((text,src),[]):
  row=f.iloc[j]
  local,_=sf.read(d/'wav'/row.split/row.wav_file_name,frames=len(a),dtype='float32')
  n=min(len(a),len(local));c=np.corrcoef(a[:n],local[:n])[0,1] if n>=512 and np.std(a[:n])>1e-6 and np.std(local[:n])>1e-6 else -1.
  scores.append((c,row.split+'/'+row.wav_file_name))
 score,match=max(scores,default=(-1.,''))
 return wav,text,'prefix_match' if score>=.99 else 'unresolved',match,score
with cf.ThreadPoolExecutor(24) as ex: rows=list(ex.map(audit,pairs.itertuples(index=False,name=None)))
out=pd.DataFrame(rows,columns=['wavname','text','evidence','matches','corr']);out.to_csv(root/'relate_audio_audit.csv',index=False);print(out.evidence.value_counts(),flush=True)
