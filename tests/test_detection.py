"""Smoke and contract tests for composite detection."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'08_Detection'))
from detector import detect, annotate
from evaluate import iou, match, failure_breakdown
from scenes import generate, split_indices

class DetectionTests(unittest.TestCase):
    def canvas(self):
        im=Image.new('L',(400,300),255); d=ImageDraw.Draw(im); d.rectangle((80,80,150,150),outline=0,width=3); d.rectangle((260,100,330,170),outline=0,width=3); return im
    def test_boxes_polarity_transparency(self):
        im=self.canvas(); a=detect(im); b=detect(ImageOps.invert(im))
        rgba=Image.new('RGBA',im.size,(0,0,0,0)); rgba.putalpha(ImageOps.invert(im)); c=detect(rgba)
        for other in (b,c):
            self.assertEqual([(o['box'],o['class_name']) for o in a['objects']],[(o['box'],o['class_name']) for o in other['objects']])
        self.assertEqual(a['count'],2)
        self.assertEqual(a['objects'][0]['class_name'],a['objects'][1]['class_name'])
        self.assertEqual(sum(a['counts_per_class'].values()),a['count']); self.assertEqual(annotate(im,a).mode,'RGB')
    def test_blank_noise_frame(self):
        for im in (Image.new('L',(200,200),255),Image.new('L',(200,200),0),Image.new('RGBA',(200,200))): self.assertEqual(detect(im)['count'],0)
        im=Image.new('L',(400,300),255); d=ImageDraw.Draw(im); d.rectangle((1,1,398,298),outline=0,width=2); d.rectangle((100,100,180,180),outline=0,width=3); d.point((300,200),fill=0)
        self.assertEqual(detect(im)['count'],1)
    def test_disconnected_and_touching(self):
        im=Image.new('L',(400,300),255); d=ImageDraw.Draw(im)
        d.rectangle((100,80,220,200),outline=0,width=3); d.ellipse((140,120,146,126),fill=0)
        self.assertEqual(detect(im)['count'],1)
        d.rectangle((220,100,270,150),outline=0,width=3)
        detect(im)  # Touching objects need only be handled without crashing.

    def test_single_and_close(self):
        im=Image.new('L',(600,400),255); d=ImageDraw.Draw(im)
        d.rectangle((100,100,200,200),outline=0,width=3)
        self.assertEqual(detect(im)['objects'][0]['box'],[100,100,201,201])
        d.rectangle((215,100,315,200),outline=0,width=3)
        self.assertEqual(detect(im)['count'],2)

    def test_neighbour_ink_isolation(self):
        import detector
        image=Image.new('L',(80,80),255); d=ImageDraw.Draw(image)
        d.rectangle((10,10,60,60),outline=0,width=2); d.rectangle((25,25,35,35),fill=0)
        labels=np.zeros((80,80),np.int32)
        labels[10:12,10:61]=1; labels[59:61,10:61]=1
        labels[10:61,10:12]=1; labels[10:61,59:61]=1; labels[25:36,25:36]=2
        captures=[]
        def classify(features):
            captures.append(features.copy())
            return {'predicted_class':'cat','class_index':0,'top3':[]}
        with patch.object(detector,'groups',return_value=(labels,[[10,10,61,61,400,[1]]])), patch.object(detector,'classify_features',side_effect=classify):
            detect(image)
            d.rectangle((25,25,35,35),fill=255)
            detect(image)
        np.testing.assert_array_equal(captures[0],captures[1])

    def triangles(self, shift):
        im=Image.new('L',(600,500),255); d=ImageDraw.Draw(im)
        d.line([(100,100),(300,100),(100,300),(100,100)],fill=0,width=3)
        d.line([(240+shift,60+shift),(240+shift,260+shift),(40+shift,260+shift),(240+shift,60+shift)],fill=0,width=3)
        return im

    def test_overlapping_boxes_with_separate_strokes(self):
        objects=detect(self.triangles(100))['objects']
        self.assertEqual(len(objects),2)
        a,b=(o['box'] for o in objects)
        self.assertGreater(iou(a,b),0)  # The boxes overlap; the strokes do not.

    def test_nearly_touching_strokes_stay_grouped(self):
        self.assertEqual(detect(self.triangles(60))['count'],1)

    def test_uneven_separate_parts_stay_grouped(self):
        im=Image.new('L',(600,400),255); d=ImageDraw.Draw(im)
        d.line([(100,300),(100,100),(300,100)],fill=0,width=3)
        d.ellipse((200,200,280,280),outline=0,width=3)  # Detached part, under 0.65 of the rest.
        self.assertEqual(detect(im)['count'],1)

    def test_matching(self):
        a={'box':[0,0,10,10]}; b={'box':[5,0,15,10]}; self.assertAlmostEqual(iou(a['box'],b['box']),1/3); self.assertEqual(match([a,a],[a]),[(0,0)])
    def test_failure_breakdown(self):
        box=lambda b: {'box':b}
        truth=[box([0,0,100,100])]
        parts=[box([0,0,40,100]),box([60,0,100,100])]
        self.assertEqual(failure_breakdown(truth,parts,match(truth,parts)),dict(split_truth_boxes=1,merge_prediction_boxes=0,other_missed_truth_boxes=0,other_false_positive_boxes=0))
        # Neighbouring boxes intersect but neither prediction is mostly inside.
        neighbours=[box([80,0,180,100]),box([90,0,190,100])]
        result=failure_breakdown(truth,neighbours,match(truth,neighbours))
        self.assertEqual(result['split_truth_boxes'],0)
        self.assertEqual(result['other_missed_truth_boxes'],1)
        self.assertEqual(result['other_false_positive_boxes'],2)
        truth=[box([0,0,80,100]),box([20,0,100,100])]
        pred=[box([0,0,100,100])]
        self.assertEqual(failure_breakdown(truth,pred,match(truth,pred))['merge_prediction_boxes'],1)
        # Exactly 50% does not count as mostly inside.
        self.assertEqual(failure_breakdown([box([0,0,50,100])],[box([0,0,100,100]),box([0,0,100,100])],[])['split_truth_boxes'],0)

    def test_specks_and_small_canvas(self):
        im=Image.new('L',(1200,900),255); d=ImageDraw.Draw(im)
        d.rectangle((100,100,399,399),outline=0,width=4)
        for x,diameter in ((600,6),(750,10),(900,16)):
            d.ellipse((x,100,x+diameter-1,100+diameter-1),fill=0)
        self.assertEqual(detect(im)['count'],1)
        small=Image.new('L',(28,28),255); ImageDraw.Draw(small).rectangle((8,8,19,19),outline=0,width=2)
        self.assertEqual(detect(small)['count'],1)

    def test_noise_runtime(self):
        for rate in (.003,.02):
            page=np.full((900,1200),255,np.uint8)
            page[np.random.default_rng(0).random(page.shape)<rate]=0
            start=time.perf_counter(); detect(page)
            self.assertLess(time.perf_counter()-start,5)

    def test_transparent_annotation(self):
        for ink in ((0,0,0,255),(255,255,255,255)):
            im=Image.new('RGBA',(100,100),(0,0,0,0))
            ImageDraw.Draw(im).rectangle((25,25,75,75),outline=ink,width=3)
            output=np.asarray(annotate(im,detect(im)))
            self.assertGreater(np.max(np.abs(output[40,25].astype(int)-output[5,5].astype(int))),100)

    def test_generator(self):
        _,train,test=split_indices(); self.assertFalse(set(train)&set(test))
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            x=generate(a,'dev','close',2,42); y=generate(b,'dev','close',2,42); self.assertEqual(x,y)
            ids=[o['source_index'] for s in x['scenes'] for o in s['objects']]; self.assertEqual(len(ids),len(set(ids)))
    def test_cli(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.png'; self.canvas().save(p)
            cmd=[sys.executable,str(ROOT/'08_Detection/detect.py'),str(p)]
            r=subprocess.run(cmd,capture_output=True,text=True); self.assertEqual(r.returncode,0); self.assertEqual(json.loads(r.stdout)['count'],2)
            Image.new('L',(100,100),255).save(p)
            r=subprocess.run(cmd,capture_output=True,text=True); self.assertEqual(r.returncode,0); self.assertEqual(json.loads(r.stdout)['status'],'no_object')
            p.write_bytes(b'not an image')
            r=subprocess.run(cmd,capture_output=True,text=True); self.assertNotEqual(r.returncode,0); self.assertEqual(len(r.stderr.splitlines()),1)
            r=subprocess.run(cmd+['--output',str(p)],capture_output=True,text=True); self.assertNotEqual(r.returncode,0)
            r=subprocess.run([sys.executable,str(ROOT/'08_Detection/detect.py'),str(p)+'missing'],capture_output=True,text=True); self.assertNotEqual(r.returncode,0)
if __name__=='__main__': unittest.main()
