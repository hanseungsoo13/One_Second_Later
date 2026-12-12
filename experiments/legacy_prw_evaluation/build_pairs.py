#!/usr/bin/env python3
"""Build PRW official-test pairs from consecutive available frames in each segment."""
from pathlib import Path
from collections import Counter
import json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat
from PIL import Image

SRC=Path('/root/dataset/PersonSearch/PRW-v16.04.20'); OUT=Path(__file__).resolve().parent

def read_boxes(name):
    path=SRC/'annotations'/f'{name}.jpg.mat'; data=loadmat(path); keys=[k for k in data if not k.startswith('__')]
    arr=[data[k] for k in keys if isinstance(data[k],np.ndarray) and data[k].ndim==2 and data[k].shape[1]==5]
    if len(arr)!=1: raise ValueError(f'Unexpected annotations {name}: {[(k,getattr(data[k],"shape",None)) for k in keys]}')
    boxes={}; duplicates=set()
    for ident,x,y,w,h in arr[0]:
        if ident<=0 or int(ident)!=ident or not np.isfinite([ident,x,y,w,h]).all() or w<=0 or h<=0: continue
        person=int(ident)
        if person in boxes: duplicates.add(person)
        else: boxes[person]=[float(x),float(y),float(w),float(h)]
    for p in duplicates: boxes.pop(p,None)
    return name,(boxes,len(duplicates))

def main():
    names=[str(row[0][0]) for row in loadmat(SRC/'frame_test.mat')['img_index_test']]; assert len(names)==len(set(names))
    nameset=set(names); train=[str(row[0][0]) for row in loadmat(SRC/'frame_train.mat')['img_index_train']]; assert not (set(train) & nameset)
    groups={}
    for name in names+train:
        m=re.fullmatch(r'(c\d+s\d+)_(\d+)',name)
        if not m: raise ValueError(name)
        groups.setdefault(m[1],[]).append((int(m[2]),name))
    pairs=[]
    for group in groups.values():
        group.sort(); pairs.extend((a[1],b[1]) for a,b in zip(group,group[1:]) if a[1] in nameset and b[1] in nameset)
    pairs.sort()
    needed=sorted({n for pair in pairs for n in pair}); print('test frames',len(names),'frame pairs',len(pairs),'annotations to read',len(needed),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool: data=dict(pool.map(read_boxes,needed))
    out=OUT/'PRW-test'; out.mkdir(exist_ok=True); count=Counter(); frames={}
    with (out/'val.jsonl').open('w') as f:
        for src,dst in pairs:
            ann,dups=data[src]; nxt,dups2=data[dst]; count['duplicate_ids_removed']+=dups+dups2
            ids=sorted(ann.keys() & nxt.keys()); count['matched_id_pairs']+=len(ids)
            if not ids: continue
            image=SRC/'frames'/f'{src}.jpg'; target=SRC/'frames'/f'{dst}.jpg'
            if not image.is_file() or not target.is_file(): raise FileNotFoundError(str(image))
            if src not in frames:
                with Image.open(image) as im: frames[src]=list(im.size)
            seq=src.rsplit('_',1)[0]
            for ident in ids:
                box=ann[ident]; future=nxt[ident]; fx,fy,fw,fh=future
                rec={'sequence':'PRW-test','camera_segment':seq,'person_id':ident,'track_id':f'{seq}:{ident}','frame':int(src.rsplit('_',1)[1]),'image_path':str(image),'image_size':frames[src],'bbox_xywh':box,'target_frame':int(dst.rsplit('_',1)[1]),'target_image_path':str(target),'target_bbox_xywh':future,'target_bottom_center_xy':[fx+fw/2,fy+fh],'source_frame_gap':int(dst.rsplit('_',1)[1])-int(src.rsplit('_',1)[1])}
                f.write(json.dumps(rec,separators=(',',':'))+'\n'); count[f'sequence_{seq}']+=1
    summary={'assumption':'next available PRW frame in same camera segment; both frames in official test split; time interval unknown and source frame gaps vary','split':'official PRW frame_test; all positive known IDs including IDs that may also appear in PRW training','test_frames':len(names),'candidate_frame_pairs':len(pairs),'records':count['matched_id_pairs'],'counts':dict(count)}
    (OUT/'pair_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
