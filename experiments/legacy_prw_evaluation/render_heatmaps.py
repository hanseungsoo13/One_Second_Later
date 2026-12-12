#!/usr/bin/env python3
"""Overlay saved model probabilities on PRW examples and show the next frame."""
from pathlib import Path
import json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent; results=root.parents[1]/'outputs/collected/PRW_evaluation/results_20261123'; out=results/'heatmaps'; out.mkdir(parents=True,exist_ok=True)
records=[json.loads(x) for x in (root/'PRW-test'/'val.jsonl').open() if x.strip()]
pred={name:np.load(results/name/'previews.npz') for name in ('e2a','e2b','e2c')}; ids=pred['e2a']['indices'].tolist()
assert all(pred[name]['indices'].tolist()==ids for name in pred)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17); small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
for j,idx in enumerate(ids):
 r=records[idx]; image=Image.open(r['image_path']).convert('RGB'); future=Image.open(r['target_image_path']).convert('RGB'); w,h=image.size; assert future.size==(w,h)
 x,y,bw,bh=r['bbox_xywh']; tx,ty,tw,th=r['target_bbox_xywh']; current=[x+bw/2,y+bh]; gt=r['target_bottom_center_xy']
 xs=[x,x+bw,tx,tx+tw];ys=[y,y+bh,ty,ty+th]
 for name in pred:
  px,py=pred[name]['points'][j]
  if abs(px-current[0])<max(4*bw,2*bh) and abs(py-current[1])<3*bh: xs.append(px);ys.append(py)
 padx=max(bw*.8,bh*.4,70);pady=max(bh*.3,60); crop=(max(0,int(min(xs)-padx)),max(0,int(min(ys)-pady)),min(w,int(max(xs)+padx)),min(h,int(max(ys)+pady)))
 sheet=Image.new('RGB',(2000,650),'#111827'); draw=ImageDraw.Draw(sheet); draw.text((15,10),f"{r['camera_segment']} frame {r['frame']} -> {r['target_frame']}   person {r['person_id']}   source frame gap {r['source_frame_gap']} (time unknown)",font=font,fill='white'); draw.text((15,35),'Green: current box | Cyan: current foot | Yellow: future GT | Red cross: predicted peak | Red: relative probability',font=small,fill='white')
 for col,name in enumerate(('e2a','e2b','e2c','next')):
  if name!='next':
   heat=pred[name]['heatmaps'][j]; sx,sy=pred[name]['scales'][j];ox,oy=map(int,pred[name]['offsets'][j]); nw,nh=round(w*float(sx)),round(h*float(sy)); hh=F.interpolate(torch.from_numpy(heat)[None,None],size=(384,640),mode='bilinear',align_corners=False)[0,0].numpy()[oy:oy+nh,ox:ox+nw]; hh=np.asarray(Image.fromarray(hh).resize((w,h),Image.Resampling.BILINEAR)); hh=hh/(hh.max()+1e-20); rgb=np.asarray(image,dtype=np.float32); alpha=(hh*.7)[...,None]; color=np.zeros_like(rgb);color[:,:,0]=255; view=Image.fromarray(np.uint8(rgb*(1-alpha)+color*alpha)).crop(crop)
  else:view=future.crop(crop)
  view.thumbnail((480,515),Image.Resampling.LANCZOS); left=col*500+(500-view.width)//2; top=110+(515-view.height)//2; sheet.paste(view,(left,top)); sx=view.width/(crop[2]-crop[0]);sy=view.height/(crop[3]-crop[1]); trans=lambda p:(left+(p[0]-crop[0])*sx,top+(p[1]-crop[1])*sy)
  if name=='next': draw.rectangle((*trans((tx,ty)),*trans((tx+tw,ty+th))),outline='yellow',width=3); draw.text((col*500+12,76),'NEXT FRAME (GT)',font=font,fill='white')
  else:
   draw.rectangle((*trans((x,y)),*trans((x+bw,y+bh))),outline='#00ff55',width=3); px,py=trans(current);draw.ellipse((px-5,py-5,px+5,py+5),fill='cyan',outline='black'); px,py=trans(gt);draw.ellipse((px-5,py-5,px+5,py+5),fill='yellow',outline='black')
   px,py=trans(pred[name]['points'][j]);draw.line((px-6,py-6,px+6,py+6),fill='red',width=3);draw.line((px-6,py+6,px+6,py-6),fill='red',width=3)
   ex,ey=pred[name]['points'][j]; err=math.hypot(ex-gt[0],ey-gt[1]);draw.text((col*500+12,76),f'{name.upper()}  FDE {err:.1f} px',font=font,fill='white')
 sheet.save(out/f'{j+1:02d}_{r["camera_segment"]}_{r["frame"]}_id{r["person_id"]}.jpg',quality=93)
print('saved',len(ids),'visualizations to',out)
