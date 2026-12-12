# Speaker notes — about 10 minutes (11 slides + live demo)

> These notes explain what to say; they are not a script to memorise. Cumulative timing is shown next to each heading.

## Before the presentation (once, from the project folder)

```bash
.venv/bin/python 08_Detection/scenes.py --source test --set clean --scenes 12 --seed 42 --output demo_pages/clean
.venv/bin/python 08_Detection/scenes.py --source test --set overlap --scenes 12 --seed 42 --output demo_pages/overlap
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

Open the dashboard pages once before presenting so the first load is done, and keep the files in an easy-to-reach folder.

## Slides

1. **Title (0:00–0:20):** introduce the project and the team: 8 classes and 16,000 drawings.
2. **Objectives (0:20–0:50):** recognise, locate and count. Also compare features and models, and explore the data with K-Means.
3. **Data (0:50–1:30):** Quick, Draw!, cropped, resized and centred to 28×28. Split 11,200 / 2,400 / 2,400. The final models were trained on 13,600.
4. **Features (1:30–2:00):** Pixel 784, HOG 324, Shape 12. The classifiers use HOG.
5. **Classification and cross-validation (2:00–3:00):** the best model is RBF SVM + HOG with 87.00% test accuracy. Stratified 5-fold on training data only: 86.71% ± 0.51. Scaling is done inside each fold. The test set was used more than once during development, so its figures are indicative.
6. **Probabilities (3:00–3:40):** the decision score only ranks the classes; it is not a percentage. We built a separate calibrated copy (sigmoid): accuracy 87.12%, ECE 0.0816. These are estimates, not guarantees. The original model is unchanged and is the default.
7. **K-Means (3:40–4:20):** K = 4/4/12. A cluster is not a class, and the agreement is weak. An uploaded image gets its cluster from the saved model and appears on the PCA plot; PCA is for viewing only.
8. **Detection (4:20–4:50):** ink → grouping of connected parts → box → HOG + RBF SVM for each part → count. There is no trained detector. Solid dark edge bands are blanked first, and captions, watermarks and small marks away from the drawings are dropped before grouping. The trained models are unchanged.
9. **Detection evaluation (4:50–5:30):** exact total count: 91.8% for well-separated, 87.5% for close, 28.5% for overlapping. These are synthetic pages, measured before the latest preprocessing and detection fixes (a re-check showed no material change). **There is no independent evaluation on real drawings.** A small check on 17 supplied images, used while developing the fixes, went from 7/16 to 9/16 correct single predictions (dogs 3/11 → 5/11) and from 7/15 to 13/15 correct one-object counts; say clearly that it guided the fixes and is not independent.

## 10. Live demo (5:30–9:00)

Talk about the interface on slide 10 and open Streamlit:

| Time | Page | What to do | What to say |
|---|---|---|---|
| 60 s | Image Prediction (Single) | Upload `06_Samples/house/house_1.png`, then `06_Samples/cat/cat_5.png`. Then change the Classifier to `RBF SVM (calibrated)` | The default shows scores. The calibrated model shows probabilities: the cat is predicted as dog at 71.8%, which is a real error. There is also the cluster table. |
| 50 s | Image Prediction (Multi-object) | `demo_pages/clean/scene_0005.png`, then `demo_pages/overlap/scene_0002.png` | The first has 4 objects (2 car and 2 fish). In the second, two drawings came out as one box. |
| 50 s | K-Means Clustering | Upload `house_1.png` and switch between HOG and Shape | The black mark is where the image falls. The cluster number is not a class name. |
| 50 s | Model Comparison | The table and confusion matrix, then cross-validation | The most common confusion is between cat and dog. |

If there is time left, or someone asks: Feature Visualization, Batch Prediction and Prediction History.

## 11. Conclusion (9:00–9:50)

HOG + RBF SVM is best, calibration added probabilities, clustering is weak, and overlap is the hardest case. Next steps: independent tests on real drawings, separate overlapping objects better, reject unknown input, and (with approval and new data) retrain on real-style drawings. Still unsolved: cat/dog confusion, shaded dog sketches, touching drawings.

## Expected questions

- **Why HOG?** It summarises local edge directions and suits line drawings.
- **Did you use cross-validation to choose the settings?** No. The settings were chosen on the validation set; cross-validation measures how stable the performance is.
- **Why is the calibrated accuracy slightly different?** It is a separate model, and it agrees with the original on 98.7% of the test images.
- **Why is the default not calibrated?** We kept the original model, and probabilities are available as an option.
- **Why does 87% not mean correct counting?** Detection and classification are separate steps, and any wrong box affects the page count.
- **What is the difference between classification and clustering?** The first learns from labels; the second does not.
- **Was it tested on real drawings?** Not independently. We have an evaluation tool and a plan. A small 17-image check, used while developing fixes, improved correct predictions from 7/16 to 9/16, but it is not independent evidence.
- **Did you change the models?** No. The original trained models are unchanged; only preprocessing and detection were fixed. RBF SVM v2 and the unknown-object gate are not part of the project.
- **Why do real pencil dogs still fail?** The models learned thin Quick, Draw! doodles at 28×28; cleaning the picture cannot create that style. Better results would need retraining on suitable labelled data, which has not been done.
- **What if Random Forest is not on the machine?** Its file exceeds the GitHub limit; the comparison page shows its saved figures.
