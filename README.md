# NetShield

**A Machine Learning-Based Network Intrusion Detection and Comparative Analysis System**

NetShield analyses recorded network connection records from the **NSL-KDD** dataset with two different detectors - a transparent **rule-based engine** and a **Random Forest** classifier - and compares them on the *same* held-out test records. Results are explored in a dark, SOC-style **Streamlit** dashboard, and every analysis can be saved to a local **SQLite** history.

> **Scope:** NetShield works on a *static, labelled dataset*. It is an offline analysis and teaching tool, **not** a live network monitor.

![Security dashboard](docs/screenshots/07_dashboard.png)

---

## Contents
1. [Overview](#1-overview) · 2. [Problem statement](#2-problem-statement) · 3. [Objectives](#3-objectives) · 4. [Features](#4-features) · 5. [Technologies](#5-technologies) · 6. [Architecture](#6-system-architecture) · 7. [Dataset](#7-dataset) · 8. [Installation](#8-installation-windows--vs-code) · 9. [Running](#9-running-the-project) · 10. [Screenshots](#10-screenshots) · 11. [Results](#11-model-performance) · 12. [Testing](#12-testing) · 13. [Limitations](#13-limitations) · 14. [Future work](#14-future-enhancements) · 15. [Git upload](#15-uploading-to-github) · 16. [References](#16-references)

More documents: [`docs/WINDOWS_SETUP_GUIDE.md`](docs/WINDOWS_SETUP_GUIDE.md) (step-by-step, beginner explanations) and [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) (abstract, requirements, methodology, results, conclusion).

## 1. Overview
Networks produce far more traffic than people can inspect. Traditional intrusion detection uses hand-written rules; machine learning instead learns patterns from labelled examples. NetShield implements both and measures - honestly, on the same data - where each one works and where it fails.

## 2. Problem statement
Computer networks continuously generate large volumes of traffic, making it difficult to identify malicious activity manually. Attacks such as Denial of Service (DoS), Probing, Remote-to-Local (R2L) and User-to-Root (U2R) hide inside that traffic. Rule-based systems depend on predefined conditions and can miss patterns their authors did not anticipate. NetShield analyses connection records with predefined security rules *and* machine learning, and compares the two on detection performance, accuracy and false alarm rate.

## 3. Objectives
1. Analyse network traffic records. 2. Detect normal and malicious activity. 3. Implement rule-based detection. 4. Implement ML-based detection. 5. Compare both approaches. 6. Visualise attacks in an interactive dashboard. 7. Keep scan history and analysis reports.

## 4. Features
| Area | What it does |
|---|---|
| **Data handling** | Loads the header-less NSL-KDD files (or CSVs with headers), validates column count, cleans invalid values, maps 39 attack names to DoS / Probe / R2L / U2R, creates binary Normal/Attack labels |
| **Rule engine** (`src/rule_engine.py`) | 8 documented rules, configurable thresholds, rules can be switched off, every alert lists the rule(s) that fired |
| **Machine learning** (`src/train_model.py`) | Random Forest (main) + Logistic Regression (baseline), 5-fold stratified cross-validation, final test on untouched `KDDTest+` |
| **Comparison** | Rule-based, Random Forest, Logistic Regression and a hybrid (rules OR ML) on identical test records: accuracy, precision, recall, F1, detection rate, FPR, FNR, ROC-AUC, confusion matrices, per-category and per-attack detection, detection time |
| **Risk levels** | Low / Medium / High with a published, deterministic rule (see below) |
| **Dashboard** | 6 pages: Security Dashboard, Traffic Analysis, Intrusion Detection, Model Performance, Attack Analysis, Scan History |
| **History** | SQLite database; browse, filter, export CSV, delete |

**Risk classification** (the ML score is the model's confidence, *not* the real-world probability of an attack):

| Risk | Condition |
|---|---|
| High | rule engine = Attack **and** Random Forest = Attack **and** ML score >= 0.80 |
| Medium | at least one detector says Attack (but not the High case) |
| Low | neither detector raised an alarm |

## 5. Technologies
Python 3.10-3.13 · Streamlit · pandas / NumPy · scikit-learn (Random Forest, Logistic Regression, Pipeline) · Plotly · SQLite (`sqlite3`) · joblib · matplotlib (report image) · pytest.

## 6. System architecture

```mermaid
flowchart LR
    U[User / Browser] --> UI[Streamlit pages<br/>app.py + pages/]
    UI --> PRE[preprocessing.py<br/>validate · clean · label]
    PRE --> RULE[rule_engine.py<br/>8 threshold rules]
    PRE --> PIPE[Saved sklearn Pipeline<br/>encode + Random Forest]
    RULE --> PRED[prediction.py<br/>combine verdicts + risk]
    PIPE --> PRED
    PRED --> UI
    PRED --> DB[(SQLite<br/>database.py)]
    DB --> UI
    TRAIN[train_model.py<br/>fit · evaluate · save] --> PIPE
    TRAIN --> RES[reports/evaluation_results.json<br/>+ evaluation_report.png]
    RES --> UI
```

Training and the app share **one** preprocessing pipeline stored inside the saved model, so uploaded data is transformed exactly as the training data was. Encoders are fitted on `KDDTrain+` only; `KDDTest+` is never used for fitting or tuning (rule thresholds were also inspected on the training file only).

```
NetShield/
├── app.py                     # entry point + sidebar navigation
├── requirements.txt  .gitignore  README.md
├── .streamlit/config.toml     # dark navy theme
├── data/                      # put KDDTrain+.txt and KDDTest+.txt here (not in git)
├── models/intrusion_model.pkl # created by train_model.py (not in git)
├── sample_data/sample_traffic.csv   # 300 real KDDTest+ rows for quick demos
├── src/
│   ├── config.py              # paths, column names, attack mapping, column docs
│   ├── preprocessing.py       # load · clean · label · encoding pipeline
│   ├── rule_engine.py         # rule-based detector
│   ├── train_model.py         # train + evaluate + save (run once)
│   ├── prediction.py          # run both detectors, risk classification
│   ├── evaluation.py          # metrics
│   ├── database.py            # SQLite
│   ├── charts.py  ui.py       # Plotly figures, shared Streamlit helpers
├── pages/                     # the 6 dashboard pages
├── tests/                     # 59 pytest tests
├── reports/evaluation_report.png
└── docs/                      # guides, report, screenshots
```

## 7. Dataset
**NSL-KDD** - an improved version of the KDD Cup 1999 intrusion data set (redundant records removed) by Tavallaee, Bagheri, Lu and Ghorbani, University of New Brunswick. Official page: <https://www.unb.ca/cic/datasets/nsl.html>. 41 features per connection record + attack label + difficulty score.

Counts below were **calculated from the files**, not typed in:

| File | Records | Normal | Attack | DoS | Probe | R2L | U2R |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KDDTrain+.txt` | 125,973 | 67,343 | 58,630 | 45,927 | 11,656 | 995 | 52 |
| `KDDTest+.txt` | 22,544 | 9,711 | 12,833 | 7,460 | 2,421 | 2,885 | 67 |

`KDDTest+` deliberately contains attack types absent from training (3,750 attack records, e.g. `mscan`, `apache2`, `processtable`) - this is why test accuracy is far below cross-validation accuracy (section 11).

Files used for the reported results (SHA-256, so you can verify yours):
`KDDTrain+.txt` `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95` ·
`KDDTest+.txt` `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84`

**Download:** get `KDDTrain+.txt` and `KDDTest+.txt` from the official page above (or a public mirror such as <https://github.com/defcom17/NSL_KDD>) and place them in the `data/` folder. They are not committed to Git; the project ZIP may already contain them.

## 8. Installation (Windows + VS Code)
1. Install **Python 3.10-3.13** from python.org (tick *Add python.exe to PATH*) and **VS Code**.
2. Open the `NetShield` folder in VS Code (*File -> Open Folder*), then open a terminal (*Terminal -> New Terminal*).
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. (In VS Code choose *Python: Select Interpreter -> .venv*.)
4. Install the libraries:
   ```powershell
   pip install -r requirements.txt
   ```
5. Make sure `data\KDDTrain+.txt` and `data\KDDTest+.txt` exist.

## 9. Running the project
```powershell
python -m src.train_model     # ~1-2 min: trains, evaluates, saves model + reports
streamlit run app.py          # opens http://localhost:8501
```
`train_model` prints a results table and creates `models/intrusion_model.pkl`, `reports/evaluation_results.json` and `reports/evaluation_report.png`. (Add `--skip-cv` for a faster run without cross-validation.)

**Demo script:** *Traffic Analysis* -> upload `data/KDDTest+.txt` -> *Intrusion Detection* -> run detection -> *Save to history* -> *Model Performance* (compare, confusion matrices) -> *Attack Analysis* -> *Scan History* -> *Security Dashboard*.

## 10. Screenshots
| | |
|---|---|
| ![Traffic analysis](docs/screenshots/02_traffic_analysis.png) **Traffic Analysis** | ![Intrusion detection](docs/screenshots/03_intrusion_detection.png) **Intrusion Detection** |
| ![Model performance](docs/screenshots/04_model_performance.png) **Model Performance** | ![Confusion matrices](docs/screenshots/04b_confusion.png) **Confusion matrices** |
| ![Attack analysis](docs/screenshots/05_attack_analysis.png) **Attack Analysis** | ![Scan history](docs/screenshots/06_scan_history.png) **Scan History** |

## 11. Model performance
Measured on all 22,544 records of the untouched `KDDTest+` (Attack = positive class). Produced by `python -m src.train_model` (scikit-learn 1.9.1, Random Forest 100 trees, seed 42). Re-running on your machine should give the same or very similar values.

| Detector | Accuracy | Precision | Recall (detection rate) | F1 | False-positive rate | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Rule-based (8 rules) | 74.63% | 97.73% | 56.74% | 71.80% | **1.74%** | n/a (yes/no output) |
| **Random Forest** | 78.72% | 96.99% | 64.62% | 77.57% | 2.65% | 0.961 |
| Logistic Regression (baseline) | 75.35% | 91.74% | 62.32% | 74.22% | 7.41% | 0.793 |
| Hybrid (rules OR Random Forest) | 81.53% | 96.94% | 69.75% | 81.13% | 2.91% | n/a |

Confusion matrices (rows = actual, columns = predicted; `[[TN, FP], [FN, TP]]`): rule-based `[[9542, 169], [5551, 7282]]` · Random Forest `[[9454, 257], [4540, 8293]]`.

**Detection rate per attack category (KDDTest+)**

| Category | Records | Rule-based | Random Forest | Hybrid |
|---|---:|---:|---:|---:|
| DoS | 7,460 | 77.7% | 83.8% | 85.7% |
| Probe | 2,421 | 40.1% | 77.4% | 77.8% |
| R2L | 2,885 | 16.6% | 5.3% | 21.9% |
| U2R | 67 | 55.2% | 14.9% | 61.2% |

**How to read this honestly**
- Random Forest has the best accuracy, F1 and ROC-AUC of the single detectors, and is far better on Probe attacks - but the **rule engine has the lowest false-alarm rate** (1.74% vs 2.65%) and **beats Random Forest on R2L and U2R**, because rules like *failed logins* and *root shell* look directly at the suspicious feature while the forest saw very few such examples in training (995 R2L, 52 U2R).
- Both approaches **miss many attacks** (recall 57-65%). 5-fold cross-validation on the training file gave 99.89% accuracy, but `KDDTest+` is much harder: it contains attack types never seen in training (the Random Forest detects 35.1% of those records, the rules 24.3%). Cross-validation measures *familiar* traffic; the test score is the realistic one.
- Detection time on 22,544 records (median of 3 runs, this machine): rules 0.024 s (≈1.1 µs/record), Random Forest 0.124 s (≈5.5 µs/record). Timing is hardware-dependent and indicative only.
- Top Random Forest features: `src_bytes`, `flag`, `dst_bytes`, `service`, `dst_host_srv_count`. Importance shows association within this dataset, not cause.

## 12. Testing
59 tests in `tests/`, run with:
```powershell
python -m pytest -q                       # everything
python -m pytest tests/test_preprocessing.py -v   # dataset loading, cleaning, labels, encoding, invalid files
python -m pytest tests/test_rules.py -v           # rule engine: normal + attack records, thresholds, errors
python -m pytest tests/test_model.py -v           # training, prediction, risk, metrics, SQLite, invalid input
python -m pytest tests/test_app.py -v             # every Streamlit page + the full demo flow (headless)
```
Tests use sample normal and attack records (`tests/conftest.py::make_record`, `sample_data/sample_traffic.csv`) and a temporary database, so your real history is never touched. App/model tests skip themselves with a clear message if you have not run `python -m src.train_model` yet.
Status when this project was packaged: **59 passed** on two Linux environments - Python 3.13 with pandas 3.0 / scikit-learn 1.9 / Streamlit 1.68, and with pandas 2.3 / scikit-learn 1.5 / Streamlit 1.44 (the older stack found and fixed one bug). They were **not** run on Windows - please run `python -m pytest -q` on your laptop to confirm.

## 13. Limitations
- **Static dataset, not live traffic.** NSL-KDD records were derived from 1998-era simulated DARPA traffic; modern attacks and encrypted traffic are not represented.
- **Connection-level features only** - no packet payloads; R2L/U2R attacks often look like normal sessions here.
- **Rules are hand-written** from public feature descriptions and the training file; thresholds are reasonable defaults, not optimal, and weak rules (failed logins, privilege indicators) cause some false alarms.
- **Distribution shift:** test attacks differ from training attacks, so scores are lower than typical cross-validation figures in the literature.
- Random Forest scores are model confidence, not real-world probabilities; the hybrid "either detector" policy raises recall at the cost of extra false alarms.
- Duplicate rows were counted, not removed, to keep record numbers aligned with the file.

## 14. Future enhancements
Hyper-parameter tuning and class weighting for rare R2L/U2R; additional models (Gradient Boosting, neural network); SHAP explanations; threshold optimisation for rules on a validation split; newer datasets (CIC-IDS2017, UNSW-NB15) and a real flow extractor for PCAP files; user accounts and alert export; Docker image.

## 15. Uploading to GitHub
```powershell
git init
git add .
git status                      # check: no data/*.txt, no models/*.pkl, no *.db
git commit -m "NetShield: ML-based network intrusion detection and comparison"
git branch -M main
git remote add origin https://github.com/<your-username>/NetShield.git
git push -u origin main
```
Create the empty repository `NetShield` on github.com first (no README/licence). The `.gitignore` already excludes the dataset, trained model, database and secrets - readers re-create them with the steps above. The project uses no credentials or API keys.

## 16. References
1. M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set," *IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, 2009, pp. 1-6. doi:10.1109/CISDA.2009.5356528
2. University of New Brunswick, Canadian Institute for Cybersecurity, *NSL-KDD dataset*. <https://www.unb.ca/cic/datasets/nsl.html>
3. *KDD Cup 1999 Data* (original data and feature descriptions), UCI KDD Archive. <http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html>
4. L. Breiman, "Random Forests," *Machine Learning*, 45(1), 5-32, 2001.
5. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, 12, 2825-2830, 2011.
6. K. Scarfone, P. Mell, *Guide to Intrusion Detection and Prevention Systems (IDPS)*, NIST SP 800-94, 2007.
7. J. McHugh, "Testing Intrusion Detection Systems: A Critique of the 1998 and 1999 DARPA Intrusion Detection System Evaluations as Performed by Lincoln Laboratory," *ACM TISSEC*, 3(4), 262-294, 2000.
8. R. Sommer, V. Paxson, "Outside the Closed World: On Using Machine Learning for Network Intrusion Detection," *IEEE Symposium on Security and Privacy*, 2010.

*NSL-KDD is provided by its authors for research use; please cite reference 1 when you use it.*
