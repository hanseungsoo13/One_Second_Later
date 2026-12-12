#!/usr/bin/env python3
"""Evaluate an existing OSL checkpoint on PRW and save heatmaps for fixed cases."""
import json, math, random, sys
from pathlib import Path
import numpy as np
import torch, yaml
from torch.utils.data import DataLoader

root=Path(__file__).resolve().parent; project=root.parents[1]; sys.path.insert(0,str(project/'src'))
from osl.data import AnnotationDataset
from osl.model import DinoBackbone,Model
from osl.evaluate import Metrics,predictions

def main():
 cfg=yaml.safe_load(Path(sys.argv[1]).read_text()); d=cfg['data']; m=cfg['model']; e=cfg['evaluation'];
 torch.set_num_threads(2); device=torch.device('cuda'); data=AnnotationDataset(d['root'],d['val'],'val',d['size'],e['person_crop']);
 candidates={}
 for i,r in enumerate(data.records):
  x,y,w,h=r['bbox_xywh']; tx,ty=r['target_bottom_center_xy']; iw,ih=r['image_size']; motion=math.hypot(tx-(x+w/2),ty-(y+h))
  if h>=100 and motion>=.12*h and 0<=tx<iw and 0<=ty<ih and x>=0 and y>=0 and x+w<iw and y+h<ih: candidates.setdefault(r['camera_segment'],[]).append(i)
 rng=random.Random(20261123); seq=sorted(candidates); rng.shuffle(seq); selected=sorted(rng.choice(candidates[s]) for s in seq[:12]); selectedset=set(selected); print('samples',len(data),'preview cases',len(selected),flush=True)
 loader=DataLoader(data,batch_size=e['batch_size'],num_workers=e['workers'],shuffle=False); model=Model(DinoBackbone(m['repo'],m['weights'],m['name']),m['variant']!='e2a',person_branch=m['variant']=='e2c').to(device)
 ckpt=torch.load(e['checkpoint'],map_location='cpu',weights_only=False); model.load_state_dict(ckpt['model']); model.eval(); print('checkpoint epoch',ckpt['epoch'],flush=True)
 metrics=Metrics(); previews=[]; cursor=0
 with torch.no_grad():
  for raw in loader:
   b={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16): logits=model(b['image'],b['bbox'],b.get('person_crop'))
   metrics.update(b,logits); points,_,p=predictions(logits,b['image'].shape[-2:]); points=(points-b['offset'])/b['scale']; batch=len(points)
   for i in range(batch):
    index=cursor+i
    if index in selectedset: previews.append({'index':index,'point':points[i].cpu().numpy(),'heatmap':p[i].reshape(logits.shape[-2:]).cpu().numpy(),'scale':b['scale'][i].cpu().numpy(),'offset':b['offset'][i].cpu().numpy()})
   cursor+=batch
   if cursor%2000<batch: print('processed',cursor,'/',len(data),flush=True)
 assert cursor==len(data) and len(previews)==len(selected)
 output=Path(e['output']); output.mkdir(parents=True,exist_ok=True); result={'model':m['variant'],'checkpoint':e['checkpoint'],'checkpoint_epoch':ckpt['epoch'],'samples':cursor,'metrics':metrics.result(),'preview_indices':selected}; (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
 np.savez_compressed(output/'previews.npz',indices=np.array([x['index'] for x in previews]),points=np.stack([x['point'] for x in previews]),heatmaps=np.stack([x['heatmap'] for x in previews]),scales=np.stack([x['scale'] for x in previews]),offsets=np.stack([x['offset'] for x in previews]))
 print('completed',m['variant'],'FDE',result['metrics']['overall/moving_0/argmax_fde_px'],flush=True)
if __name__=='__main__': main()
