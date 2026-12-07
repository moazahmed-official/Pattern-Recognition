"""Reproducible composite sketch scenes from the original split indices."""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
NAMES = json.loads((ROOT / '01_Data_Preparation/class_names.json').read_text())


def split_indices():
    y = np.load(ROOT / '01_Data_Preparation/y.npy')
    train, temp = train_test_split(np.arange(len(y)), test_size=.30, random_state=42, stratify=y)
    _, test = train_test_split(temp, test_size=.50, random_state=42, stratify=y[temp])
    assert not set(train).intersection(test)
    return y, train, test


def drawings():
    result = []
    for name in NAMES:
        with (ROOT / f'01_Data_Preparation/raw/{name}.ndjson').open() as f:
            result.extend(json.loads(line)['drawing'] for line in f)
    return result


def render(drawing, longest, width):
    pts = [(x,y) for xs,ys in drawing for x,y in zip(xs,ys)]
    if not pts: return None
    minx,miny = min(x for x,y in pts),min(y for x,y in pts)
    maxx,maxy = max(x for x,y in pts),max(y for x,y in pts)
    scale = (longest - width) / max(1, maxx-minx, maxy-miny)
    im = Image.new('L', (round((maxx-minx)*scale)+width+2, round((maxy-miny)*scale)+width+2), 255)
    d = ImageDraw.Draw(im)
    for xs,ys in drawing:
        points = [(round((x-minx)*scale)+width//2+1, round((y-miny)*scale)+width//2+1) for x,y in zip(xs,ys)]
        if len(points)>1: d.line(points, fill=0, width=width)
        elif points: d.point(points[0], fill=0)
    box = Image.eval(im, lambda x: 255-x).getbbox()
    return im.crop(box) if box else None


def gap(a,b):
    dx=max(0,a[0]-b[2],b[0]-a[2]); dy=max(0,a[1]-b[3],b[1]-a[3])
    return (dx*dx+dy*dy)**.5


def generate(output, source='dev', kind='clean', count=400, seed=42):
    output=Path(output); output.mkdir(parents=True, exist_ok=True)
    y, train, test=split_indices(); indices=train if source=='dev' else test
    raw=drawings(); rng=random.Random(seed)
    pools={i:[int(j) for j in indices if y[j]==i] for i in range(len(NAMES))}
    for p in pools.values(): rng.shuffle(p)
    scenes=[]
    for number in range(count):
        canvas=Image.new('L',(1200,900),255); objects=[]
        for k in range(rng.randint(2,6)):
            cls=rng.randrange(len(NAMES))
            if not pools[cls]: raise ValueError('Not enough unique drawings for requested scenes')
            idx=pools[cls].pop(); width=rng.randint(2,5); longest=rng.randint(90,320)
            obj=render(raw[idx],longest,width)
            if obj is None: raise ValueError(f'Empty drawing {idx}')
            ow,oh=obj.size
            for attempt in range(10000):
                if k == 1 and kind in ('close','overlap'):
                    a=objects[0]['box']; delta=rng.randint(4,19) if kind=='close' else -rng.randint(0,min(30,ow//2))
                    x=a[2]+delta; yy=rng.randint(max(0,a[1]-oh+1),min(900-oh,a[3]-1))
                    if x+ow>1200: x=a[0]-ow-delta
                else: x=rng.randint(0,1200-ow); yy=rng.randint(0,900-oh)
                box=[x,yy,x+ow,yy+oh]
                distances=[gap(box,o['box']) for o in objects]
                if k==1 and kind=='close': valid=4<=distances[0]<=19
                elif k==1 and kind=='overlap': valid=distances[0]==0
                else: valid=all(d>=20 for d in distances)
                if valid and x>=0 and x+ow<=1200: break
            else: raise RuntimeError('Could not place object')
            canvas.paste(Image.fromarray(np.minimum(np.asarray(canvas.crop(box)),np.asarray(obj))), (x,yy))
            objects.append(dict(source_index=idx,class_index=cls,class_name=NAMES[cls],box=box,longest=longest,stroke_width=width))
        filename=f'scene_{number:04d}.png'; canvas.save(output/filename)
        scenes.append(dict(image=filename,objects=objects))
    metadata=dict(source=source,set=kind,seed=seed,settings=dict(canvas=[1200,900],objects=[2,6],longest=[90,320],stroke_width=[2,5]),scenes=scenes)
    (output/'annotations.json').write_text(json.dumps(metadata,indent=2))
    return metadata


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',choices=['dev','test'],default='dev'); p.add_argument('--set',choices=['clean','close','overlap'],default='clean'); p.add_argument('--scenes',type=int,default=400); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',required=True)
    a=p.parse_args(); generate(a.output,a.source,a.set,a.scenes,a.seed)
if __name__=='__main__': main()
