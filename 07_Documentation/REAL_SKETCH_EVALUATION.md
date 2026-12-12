# Evaluating your own sketch pages

**Status: the independent evaluation below has not been run.** No independently hand-drawn pages have been supplied. A small targeted check on 17 supplied images exists (next section), but it was used while developing fixes, so it is **not** an independent test. Keep all real-image results separate from the synthetic benchmark in [RESULTS.md](RESULTS.md).

## Targeted check on supplied images (used during development; not independent)

While diagnosing poor predictions on pictures that differ from the Quick, Draw! style, the team ran 17 images found on the internet (line drawings, pencil sketches, crayon pictures; third-party, so they are **not** stored in this repository). The label of each image was assigned by eye. The original trained models were used unchanged; only preprocessing and detection were modified. **The same images guided the fixes, so these results are optimistic and must not be reported as an independent test.**

Problems found and fixed ([`preprocessing.py`](../03_Classification/preprocessing.py), [`detector.py`](../08_Detection/detector.py)):

1. **Solid dark edge bands** (letterbox bars, a wooden frame) were taken as the background, so the picture was inverted or turned grey. They are now blanked before the background is estimated.
2. **Inversion** now happens only when the marks are lighter than the background; a dim photograph of paper is no longer inverted.
3. **Coloured pictures:** the crayon or paint fill counted as ink. On a strongly coloured picture only the dark outlines are now kept.
4. **Multi-object detection only:** captions, watermarks and small decorations lying away from every large drawing are dropped before grouping. This is *not* applied in Single mode, where it lost two correct predictions.

Results on the same images, before and after (✓ correct, ✗ wrong; counts are objects found by the multi-object detector):

| # | Image | Expected | Single, before | Single, after | Count, before | Count, after |
|---|---|---|---|---|---:|---:|
| 1 | Cat, bold outline, with a small caption | cat | ✓ cat | ✓ cat | 3 | 1 |
| 2 | Cat with a sun, on textured paper, with a watermark | cat | ✓ cat | ✓ cat | 3 | 3 |
| 3 | Dog with a heart, on tinted paper, with a caption | dog | ✗ cat | ✗ cat | 4 | 1 |
| 4 | Pencil dog portrait on blue paper, wooden frame at the sides | dog | ✗ cat | ✓ dog | 2 | 1 |
| 5 | Dog outline in pencil on grey paper | dog | ✗ cat | ✗ cat | 1 | 1 |
| 6 | House with a garage, line art, with a caption | house | ✓ house | ✓ house | 2 | 1 |
| 7 | Pencil dog portrait with black bars above and below | dog | ✗ house | ✓ dog | 2 | 1 |
| 8 | Dog, bold outline, with a caption | dog | ✓ dog | ✓ dog | 1 | 1 |
| 9 | Dog in coloured pencil on a blue-and-green background | dog | ✗ house | ✗ cat | 1 | 1 |
| 10 | Pencil puppy, shaded | dog | ✗ house | ✗ house | 1 | 1 |
| 11 | Standing dog, light pencil | dog | ✓ dog | ✓ dog | 1 | 1 |
| 12 | Airplane in crayon on a blue sky with clouds | airplane | ✗ cat | ✗ cat | 1 | 1 |
| 13 | Airplane, line art, with a caption | airplane | ✓ airplane | ✓ airplane | 2 | 1 |
| 14 | Page of three drawings: dog, helicopter, cat | dog, helicopter (unsupported), cat | — | — | 2 | 2 |
| 15 | Cartoon dog with patterned side panels and a hand | dog | ✗ cat | ✗ cat | 2 | 2 |
| 16 | Dog with a caption, a small inset dog and a stock-photo mark | dog | ✗ tree | ✗ tree | 3 | 2 |
| 17 | Dog, bold outline | dog | ✓ dog | ✓ dog | 1 | 1 |

| Measure | Before | After |
|---|---:|---:|
| Correct Single predictions (images 1–17 except 14, i.e. 16 images) | 7/16 | **9/16** |
| of which dog | 3/11 | **5/11** |
| of which cat / house / airplane | 2/2, 1/1, 1/2 | 2/2, 1/1, 1/2 |
| Images with one drawing counted as exactly one object (15 images; image 14 and 16 excluded) | 7/15 | **13/15** |
| A composed two-drawing page with simulated uneven lighting and a dark table edge (not a real photograph) | 4 objects | **2 objects** |

Other checks, after the changes:

- The 2,400 clean validation drawings re-rendered with thin and thick pens gave identical accuracy before and after (96.5% at the original pen width). The final models were fitted on these drawings, so this only shows that nothing regressed.
- On 100 development scenes per layout, exact total counts were 89 / 83 / 21 before and 90 / 82 / 21 after (clean / close / overlap). The benchmark in [RESULTS.md](RESULTS.md) was **not** recomputed and is unchanged.
- All 24 demonstration scenes give identical detections before and after.
- Four touching drawings on one page are still counted as one object.

Still wrong or unresolved: detailed, shaded or side-view dogs are often labelled cat, house or tree (6 of the 11 dog images); the sun, a patterned side panel and a small inset picture can still be counted as objects; touching and overlapping drawings merge; a helicopter is not one of the eight classes and is forced into one of them. The trained models only saw thin, centred Quick, Draw! doodles at 28×28, which preprocessing cannot turn into the style of these pictures.

---



## 1. Collect 10–20 pages

- Ask people to draw by hand; do not generate pages or reuse dataset images. Using several people is better.
- Dark pen on plain white paper, or black strokes on a white canvas in a drawing app.
- 2–6 drawings per page from: cat, dog, car, tree, house, bicycle, airplane, fish.
- Include mostly well-spaced pages, a few with drawings close together, and one or two that overlap.
- Photograph flat, in even light, or scan. Keep each file under 10 MB.
- Remove names and other personal details from the pages.
- Collect and label the whole set **before** running the model, and keep every page, including bad results.

## 2. Label them

Put the images in `real_sketches/` at the repository root (ignored by Git) with a `labels.csv`:

```csv
filename,expected
page01.jpg,cat:2;tree:1
page02.jpg,house:1;car:1;fish:1
```

Every image in the folder must be listed.

### Optional: ground-truth boxes

To measure localisation, add `real_sketches/boxes.csv`, one row per drawing, with the tight rectangle around its ink in image pixels (left, top, right, bottom). An image editor such as GIMP shows pixel coordinates; use the image as displayed upright.

```csv
filename,class,x1,y1,x2,y2
page01.jpg,cat,120,80,410,330
page01.jpg,cat,520,90,760,300
page01.jpg,tree,300,420,480,800
```

A page's boxes must agree with its counts in `labels.csv`. Pages without boxes are still evaluated by counts.

## 3. Run

```sh
.venv/bin/python 08_Detection/evaluate_real.py real_sketches --output real_results
```

It writes `real_results/results.csv`, `summary.json` and one annotated image per readable page.

## 4. What is recorded

| Failure | With boxes | Without boxes |
|---|---|---|
| Counting | `count_exact`, `classes_exact` | same |
| Classification | `wrong_class`: box matched (IoU ≥ 0.5) with the wrong label | by eye |
| Localisation | `poorly_localised`: overlap with the true box only 0.1–0.5 | by eye |
| Detection | `missed`: no box for a drawing; `extra`: box with no drawing | by eye |

IoU is the overlap area divided by the combined area of the two boxes. A merged box covering two drawings usually shows as one poorly localised or matched box plus one missed drawing; the annotated image tells which.

## 5. Review by eye

Open every annotated image and fill the `box_review` column with `correct`, `split`, `merged`, `wrong class`, `missed`, `extra mark` or `bad box`. Without boxes this is the only check on labels and positions, because matching counts can hide swapped boxes. Rerunning overwrites `results.csv`, so use a new output folder or copy it first.

## 6. Report

Fill in this table, keeping it apart from the synthetic benchmark:

| Item | Result |
|---|---|
| Pages / people who drew them | |
| Capture method (pen and photo, scan, drawing app) | |
| Drawings in total | |
| Pages with exact total count | |
| Pages with exact count for every class | |
| Matched / wrong class (pages with boxes) | |
| Poorly localised / missed / extra (pages with boxes) | |
| Main failure causes seen | |

Include a few annotated successes and failures. If you change the detector after seeing these pages, they are no longer an independent test.
