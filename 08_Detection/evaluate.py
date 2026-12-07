"""Evaluate generated scenes with greedy IoU matching."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from detector import detect, annotate
from inference import predict_image
from scenes import generate, NAMES


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0


def match(truth,pred,threshold=.5):
    candidates=sorted(((iou(t['box'],p['box']),i,j) for i,t in enumerate(truth) for j,p in enumerate(pred)),key=lambda v:(-v[0],v[1],v[2]))
    used_t=set(); used_p=set(); pairs=[]
    for score,i,j in candidates:
        if score<threshold: break
        if i not in used_t and j not in used_p:
            pairs.append((i,j)); used_t.add(i); used_p.add(j)
    return pairs


def failure_breakdown(truth, pred, pairs):
    """Count splits, merges and remaining unmatched boxes using area coverage."""
    matched_t = {i for i, _ in pairs}
    matched_p = {j for _, j in pairs}
    def fraction(box, container):
        intersection = max(0, min(box[2],container[2])-max(box[0],container[0])) * max(0, min(box[3],container[3])-max(box[1],container[1]))
        area = (box[2]-box[0])*(box[3]-box[1])
        return intersection / area if area else 0
    split_parts = {}
    for i, t in enumerate(truth):
        if i in matched_t: continue
        parts = {j for j, p in enumerate(pred) if fraction(p['box'], t['box']) > .5}
        if len(parts) >= 2: split_parts[i] = parts
    merge_parts = {}
    for j, p in enumerate(pred):
        # A merge swallows most of each of two or more true objects.
        parts = {i for i, t in enumerate(truth) if fraction(t['box'], p['box']) > .5}
        if len(parts) >= 2: merge_parts[j] = parts
    explained_t = set(split_parts)
    explained_p = set(merge_parts)
    for parts in merge_parts.values(): explained_t.update(parts)
    for parts in split_parts.values(): explained_p.update(parts)
    return dict(split_truth_boxes=len(split_parts), merge_prediction_boxes=len(merge_parts),
                other_missed_truth_boxes=len(set(range(len(truth))) - matched_t - explained_t),
                other_false_positive_boxes=len(set(range(len(pred))) - matched_p - explained_p))


def evaluate(output, source, kind, count, seed):
    out=Path(output); data=generate(out,source,kind,count,seed)
    tp=fp=fn=correct=exact=class_exact=ref_ok=ref_total=0
    failures = dict(split_truth_boxes=0, merge_prediction_boxes=0, other_missed_truth_boxes=0, other_false_positive_boxes=0)
    errors={n:dict(over=0,under=0,absolute=0) for n in NAMES}; examples={'success':0,'failure':0}
    for scene in data['scenes']:
        path=out/scene['image']; image=Image.open(path); result=detect(image); truth=scene['objects']; pred=result['objects']; pairs=match(truth,pred)
        tp+=len(pairs); fp+=len(pred)-len(pairs); fn+=len(truth)-len(pairs)
        correct+=sum(truth[i]['class_index']==pred[j]['class_index'] for i,j in pairs)
        exact+=len(truth)==len(pred)
        tc={n:sum(o['class_name']==n for o in truth) for n in NAMES}; pc=result['counts_per_class']
        class_exact+=tc==pc
        for n in NAMES:
            delta=pc[n]-tc[n]; errors[n]['over']+=max(delta,0); errors[n]['under']+=max(-delta,0); errors[n]['absolute']+=abs(delta)
        breakdown = failure_breakdown(truth, pred, pairs)
        for key, value in breakdown.items(): failures[key] += value
        for t in truth:
            x1,y1,x2,y2=t['box']; crop=image.crop((x1,y1,x2,y2)); pr=predict_image(crop)
            ref_ok+=pr['class_index']==t['class_index']; ref_total+=1
        success=len(pairs)==len(truth)==len(pred) and all(truth[i]['class_index']==pred[j]['class_index'] for i,j in pairs)
        label='success' if success else 'failure'
        if examples[label]<3:
            annotated=annotate(image,result); d=ImageDraw.Draw(annotated)
            for t in truth:
                x1,y1,x2,y2=t['box']; d.rectangle((x1-4,y1-4,x2+3,y2+3),outline='green',width=2)  # outside the red prediction; d.text((x1,y2+6),t['class_name'],fill='green')
            annotated.save(out/f'{label}_{examples[label]}.png'); examples[label]+=1
    div=lambda a,b: a/b if b else 0
    for v in errors.values(): v['mean_absolute']=div(v.pop('absolute'),count)
    precision=div(correct,correct+fp+(tp-correct)); recall=div(correct,correct+fn+(tp-correct))
    metrics=dict(source=source,set=kind,scenes=count,seed=seed,class_agnostic_precision=div(tp,tp+fp),class_agnostic_recall=div(tp,tp+fn),class_aware_precision=precision,class_aware_recall=recall,class_aware_f1=div(2*precision*recall,precision+recall),exact_object_count_accuracy=div(exact,count),exact_per_class_count_accuracy=div(class_exact,count),per_class_count_errors=errors,classification_accuracy_localised=div(correct,tp),tp=tp,fp=fp,fn=fn,class_aware_tp=correct,class_aware_fp=fp+tp-correct,class_aware_fn=fn+tp-correct,**failures,ground_truth_box_classification_accuracy_evaluation_only=div(ref_ok,ref_total))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); return metrics


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',choices=['dev','test'],default='dev'); p.add_argument('--set',choices=['clean','close','overlap'],required=True); p.add_argument('--scenes',type=int,default=400); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',required=True); a=p.parse_args(); evaluate(a.output,a.source,a.set,a.scenes,a.seed)
if __name__=='__main__': main()
