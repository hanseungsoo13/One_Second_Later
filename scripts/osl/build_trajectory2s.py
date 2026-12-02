#!/usr/bin/env python3
"""Build shared multi-horizon and cumulative trajectory labels from existing PersonPath22 OSL split and annotations."""
import argparse
import json
import math
from pathlib import Path


def valid(entity):
    labels = entity.get('labels', {}); box = entity.get('bb', [])
    return (labels.get('person') and not labels.get('fully_occluded') and
            len(box) == 4 and all(math.isfinite(float(x)) for x in box) and
            box[2] > 0 and box[3] > 0 and entity.get('blob', {}).get('frame_idx') is not None)


def make_records(source_records, annotation, boundary, split, max_gap_ms=300, tolerance_ms=100):
    entities = annotation['entities']
    ticks = sorted({(int(e['time']), int(e['blob']['frame_idx'])) for e in entities
                    if e.get('time') is not None and e.get('blob', {}).get('frame_idx') is not None})
    index = {tick: i for i, tick in enumerate(ticks)}
    by_tick = {}
    for e in entities:
        if not valid(e): continue
        key = (e['id'], int(e['time']), int(e['blob']['frame_idx']))
        if key in by_tick: raise ValueError(f'Duplicate person/frame: {key}')
        by_tick[key] = e
    for source in source_records:
        start = (int(source['source_time_ms']), int(source['frame']))
        i = index.get(start)
        if i is None or i + 10 >= len(ticks): continue
        span = ticks[i:i+11]
        if any(t2-t1 <= 0 or t2-t1 > max_gap_ms for (t1,_),(t2,_) in zip(span,span[1:])): continue
        if any(abs((t-start[0])-200*j) > tolerance_ms for j,(t,_) in enumerate(span)): continue
        if split == 'train' and span[-1][1] >= boundary: continue
        if split == 'val' and span[0][1] < boundary: continue
        track = [by_tick.get((source['person_id'], t, f)) for t,f in span]
        if any(e is None for e in track): continue
        points = [[float(e['bb'][0])+float(e['bb'][2])/2,
                   float(e['bb'][1])+float(e['bb'][3])] for e in track]
        result = dict(source)
        result['trajectory_xy'] = points
        result['trajectory_times_ms'] = [t-start[0] for t,_ in span]
        result['trajectory_frames'] = [f for _,f in span]
        # Keep existing one-second fields consistent with the selected 5th annotation.
        result['target_bottom_center_xy'] = points[5]
        result['target_frame'] = span[5][1]
        result['target_time_ms'] = span[5][0]
        result['time_delta_seconds'] = (span[5][0]-start[0])/1000
        yield result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Existing one-second dataset root containing summary.json')
    parser.add_argument('--output', type=Path, required=True, help='New output root for labels')
    args=parser.parse_args()
    summary=json.loads((args.source/'summary.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    totals={'train':0, 'val':0}
    for seq in summary['sequences']:
        name=seq['sequence']; directory=args.output/name; directory.mkdir()
        annotation=json.loads(Path(seq['annotation']).read_text())
        counts={}
        for split in ('train','val'):
            source=args.source/name/f'{split}.jsonl'
            records=(json.loads(line) for line in source.open() if line.strip())
            count=0
            with (directory/f'{split}.jsonl').open('w') as out:
                for record in make_records(records, annotation, seq['split_boundary_frame'], split):
                    out.write(json.dumps(record,separators=(',',':'))+'\n'); count+=1
            totals[split]+=count; counts[split]=count
        print(name, counts, flush=True)
    (args.output/'summary.json').write_text(json.dumps({'source':str(args.source.resolve()), 'horizon_steps':[3,5,7,10], 'max_gap_ms':300, 'tolerance_ms':100, 'counts':totals},indent=2)+'\n')
    print('total:',totals,flush=True)

if __name__ == '__main__': main()
