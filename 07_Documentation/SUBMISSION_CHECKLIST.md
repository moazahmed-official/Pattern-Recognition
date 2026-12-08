# Submission checklist

## Course requirements (implemented, see the reports)
- [x] Classification with KNN and SVM (plus Random Forest).
- [x] K-Means clustering.
- [x] Stratified 5-fold cross-validation with Accuracy, Precision, Recall, F1 and Confusion Matrix reported.
- [x] Live prediction: class with probability (choose KNN, Random Forest or calibrated RBF SVM) and K-Means cluster.
- [x] Data Overview with class distribution and examples.
- [x] Model selection, read-only parameter exploration and evaluation.
- [ ] Confirm against the handout that read-only parameter exploration is enough.

## Fill in before submitting
- [ ] Names, supervisor, course and date in both reports (`report/*.docx`), then export the PDFs again.
- [ ] Team contribution table in the three-page report: real contributions only.
- [ ] Team section in `README.md` of this folder.
- [ ] Any report template, page limit or citation style your course requires.
- [ ] Read the reports and confirm that everyone can explain them.

## Model and data files
- [ ] **Random Forest model**: `03_Classification/random_forest_model.joblib` (about 224 MB) is not in Git. Without it all seven pages open, but Model Comparison shows only its saved report values. Deliver it separately (compressed it is about 33 MB) or include it in the submission archive.
- [x] All other models, scalers, features and labels the dashboard needs are tracked in Git.

## Repository
- [x] Phase F changes committed (`ffb510d`), including the calibrated model.
- [x] Presentation, reorganised documentation and tracker fixes committed and pushed.
- [ ] Push only after reviewing, then clone into a new folder and run the commands below.
- [x] `.gitignore` excludes virtual environments, caches, secrets, logs and local sketch, result and demo folders.

## Run check
```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m streamlit run 09_Dashboard/app.py
```
Install well before any demonstration; the download is large.

## Archive (if a ZIP is required)
After committing, from the project folder:
```sh
git archive --format=zip -o ../sketch_recognition.zip HEAD
```
This holds tracked files only. Add the Random Forest model separately if wanted.

## Optional or still open
- [ ] Real-sketch evaluation (`REAL_SKETCH_EVALUATION.md`). If not run, say it was not done.
- [ ] Rehearse `DEMO.md` in the browser used for presenting.
