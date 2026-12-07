# Submission checklist

## Fill in before submitting
- [ ] Team members, supervisor, course and date on the report title page (`report/Technical_Report.docx`), then export the PDF again.
- [ ] Team section in `README.md` of this folder.
- [ ] Any report template, page limit or citation style your course requires.
- [ ] Read the report and confirm that everyone can explain it.

## Model and data files
- [ ] **Random Forest model**: `03_Classification/random_forest_model.joblib` (about 224 MB) is not in Git. Without it all seven pages open, but Model Comparison shows only its saved report values. Deliver it separately (compressed it is about 33 MB) or include it in the submission archive.
- [x] All other models, scalers, features and labels the dashboard needs are tracked in Git.

## Repository
- [ ] Commit the current changes; a clone made before that lacks them.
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
