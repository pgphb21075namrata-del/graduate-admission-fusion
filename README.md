# Graduate Admission: Classifier Fusion

Code and results for the paper "Does Classifier Fusion Improve Graduate Admission Advice? A Repeated, Student-Centred Evaluation of Stacking and the Choquet Integral".

## Files

| File | Purpose |
|---|---|
| `experiment.py` | Runs all models on 200 random divisions (Table II, Figs. 2 and 3) |
| `stats.py` | Corrected resampled t-tests and the borderline-error analysis (Table III, Section IV-D) |
| `sensitivity.py` | Repeats the experiment with other thresholds and settings (Section IV-E) |
| `results_by_split.csv` | Results of every model on every division |
| `Admission_Predict_Ver1.1.csv` | Dataset (500 applicants) |

## How to run

Results in the paper were produced with Python 3.13 and scikit-learn 1.9.1.

```
pip install numpy pandas scipy scikit-learn joblib
python experiment.py 200
python stats.py
python sensitivity.py
```

Run `experiment.py` first, because `stats.py` reads the files it creates.

## Dataset

M. S. Acharya, "Graduate Admission 2", Kaggle, CC0 licence:
https://www.kaggle.com/datasets/mohansacharya/graduate-admissions

Please cite: M. S. Acharya, A. Armaan, and A. S. Antony, "A comparison of regression models for prediction of graduate admissions," ICCIDS, 2019.
