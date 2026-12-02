import concurrent.futures as cf, requests,struct,zipfile,io
from pathlib import Path
u='https://sarulab.sakura.ne.jp/kanamori/RELATE_open_dataset/RELATE_wave.zip'
root=Path('results/external_ablation')
def fetch(lo,hi):
 for k in range(4):
  try:
   r=requests.get(u+f'?cd={lo}&v={k}',headers={'Range':f'bytes={lo}-{hi}'},timeout=(10,20))
   assert r.status_code==206 and len(r.content)==hi-lo+1
   return r.content
  except Exception:
   if k==3:raise
if __name__=='__main__':
 size=1346922
 with cf.ThreadPoolExecutor(20) as ex:
  body=b''.join(ex.map(lambda i:fetch(4087507277+i,4087507277+min(size,i+24576)-1),range(0,size,24576)))
 tail=struct.pack('<4s4H2IH',b'PK\x05\x06',0,0,13859,13859,size,0,0)
 (root/'relate_directory.zip').write_bytes(body+tail)
 with zipfile.ZipFile(io.BytesIO(body+tail)) as z:print([x.filename for x in z.infolist()[:8]])
