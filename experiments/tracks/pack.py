import sys,json,zipfile,hashlib
from pathlib import Path
from avd.tracks import locate,thumb,video_frames,dense_indices
from avd.images import read_image
from avd.common import sha256
dst=Path(__file__).resolve().parent
with zipfile.ZipFile(dst/'clips_t4.zip','w') as z:
 for c in ['A','D','eval','eval2']:
  v=Path('data/videos')/(c+'.mp4')
  p=Path('data/frames')/c
  meta=json.loads((p/'meta.json').read_text())
  thumbs=[thumb(img) for _,img in video_frames(v)]
  names=sorted(p.glob('*.jpg'))
  ids=locate([thumb(read_image(f)) for f in names],thumbs)
  assert len(names)==meta['n']
  for step in ([1,2,3] if c in ['A','D'] else [1]):dense_indices(ids,len(thumbs),step)
  print(c,len(thumbs),ids,flush=True)
  z.write(v,'data/videos/'+v.name)
  z.write(p/'meta.json')
  z.writestr(c+'.json',json.dumps(dict(rev=dict(zip([f.name for f in names],ids)),count=len(thumbs),video=sha256(v))))
  if c in ['A','D']:
   labels=json.loads(Path(f'data/labels/{c}.json').read_text())
   z.writestr('data/labels/'+c+'.json',json.dumps({n:labels[n] for n in json.loads(Path('data/golden.json').read_text())[c]}))
 for m in ['__init__','tracks','common','boxes','distance','metrics']:
  z.write(f'src/avd/{m}.py')
print('ready',sha256(dst/'clips_t4.zip'))
