# Smart Sketch Recognition and Multi-Object Detection

Classical pattern recognition on eight classes of Google Quick, Draw! sketches: HOG features with an RBF SVM, K-Means clustering, multi-object detection and a seven-page Streamlit dashboard.

## Quick start

Python 3.12, from this folder (other options in [Getting started](07_Documentation/GETTING_STARTED.md)):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```

The Random Forest model is too large for Git. Without it the dashboard still runs; Model Comparison shows that model's saved report values only. To include it, copy `random_forest_model.joblib` into `03_Classification/`.

## Documentation

- [Technical report (PDF)](07_Documentation/report/Technical_Report.pdf) and its [editable source](07_Documentation/report/Technical_Report.docx)
- [Project README](07_Documentation/README.md)
- [Evaluating your own sketch pages](07_Documentation/REAL_SKETCH_EVALUATION.md)
- [Demonstration plan](07_Documentation/DEMO.md)
- [Submission checklist](07_Documentation/SUBMISSION_CHECKLIST.md)

Data: [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0.
