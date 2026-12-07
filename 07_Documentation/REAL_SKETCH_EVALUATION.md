# Evaluating your own sketch pages

**Status: not run yet.** No independently hand-drawn pages have been supplied, so there are no real-sketch results. Keep them separate from the synthetic benchmark in [RESULTS.md](RESULTS.md).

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
