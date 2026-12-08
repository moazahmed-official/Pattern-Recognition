# Real hand-drawn sketch test plan — Smart Sketch Recognition

## Goal

Test the system on **new drawings actually made by hand**, independent of Google Quick, Draw! and the synthetic composite images. This is an exploratory field test, not a guarantee of accuracy under all conditions.

## What to prepare

- **20 pages** in total; each page a clear PNG or JPG image.
- White paper and a black pen at first, then some pages in pencil or imperfect lighting to test robustness.
- Drawings from the 8 classes only: cat, dog, car, tree, house, bicycle, airplane, fish.
- Have more than one person draw, and do not copy dataset images as they are.
- Freeze the program version before the experiment; do not adjust thresholds between pages based on test results.

## Suggested split of the 20 pages

| Group | Pages | Expected drawings | Purpose |
|---|---:|---|---|
| Single | 8 | One object, covering every class at least once | Measure single-image classification |
| Separated | 6 | 2–5 clearly separated objects | Detect and count separate objects |
| Close | 4 | 2–4 objects close but not touching | Test grouping and counting |
| Touching/Overlap | 2 | Two drawings that touch or overlap | Document the system's limit, without expecting high performance |

Total **20 pages**. Repeat some classes and include cat/dog in some cases, because that is a known weakness.

## Procedure

1. Give each image a unique name such as `real_001.png`; do not put the names of the people who drew them in the file name.
2. **Before running the model:** record the true number of drawings and the class of each object on the page. To measure localisation, mark a bounding box by hand for each object on the same image.
3. Photograph the sheet from above and keep the original image; do not crop drawings to improve the result after seeing it.
4. Use Single mode for single images and Multi-object mode for the other pages.
5. Record `predicted_total`, the class of each object, and any miss, extra box, wrong label, split or merge.
6. Compare the results with the ground truth and show **all** failures, not only the successful cases.
7. Add 3–4 clear images to the presentation: a success on independent images, a misclassification, and a merge or split case.

## Running

1. Start Streamlit locally: `.venv/bin/python -m streamlit run 09_Dashboard/app.py`
2. Visual testing and manual counting can be done in the interface.
3. To evaluate with the script `08_Detection/evaluate_real.py`: put the images and `labels.csv` in a `real_sketches/` folder. The columns are `filename,expected`, for example `real_009.png,car:2;tree:1`. Every image in the folder must have a row. `boxes.csv` is optional (`filename,class,x1,y1,x2,y2`). Details are in the [evaluation guide](../REAL_SKETCH_EVALUATION.md).
4. The script runs Multi-object mode on all images, so record the single-image results from the interface in Single mode. Run from the project folder:

```bash
.venv/bin/python 08_Detection/evaluate_real.py real_sketches --output real_results
```

## Metrics to report

- **Single accuracy** = correctly classified single images ÷ number of single images.
- **Exact-count accuracy** = pages with the correct total ÷ number of multi-object pages.
- **Per-class exact count** = multi-object pages where every class count is correct ÷ total multi-object pages.
- **Localisation precision/recall at IoU 0.5** *only* if there are hand-drawn reference bounding boxes with matching; otherwise do not report a localisation measure.
- State the small sample size clearly; do not generalise these percentages to all real images.

## Recording results

Use the accompanying `Real_Sketch_Evaluation_Tracker.xlsx` file, with one image per row. The file is deliberately **empty of real results**. The coloured cells are input cells, and the count-match column is calculated automatically once both counts are entered.

## Important before the discussion

- Do not present the 87% accuracy as the result of this experiment; it is an earlier dataset test figure that was reused during development.
- Do not say the system handles overlaps well; the synthetic overlap exact count is currently only 28.5%.
- The new drawings you collect are the most important independent evidence; if the result is weak, report it honestly under limitations.
- Divide the drawing, image collection and review tasks after the current steps are finished, as agreed among yourselves.
