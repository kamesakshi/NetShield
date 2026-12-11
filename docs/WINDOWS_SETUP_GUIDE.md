# NetShield - Windows + VS Code Guide (Phases 1-9)

Written for a student with basic Python. Each phase says **what we build, which file, which command, what you should see**, and **why** the important decisions were made.

---

## PHASE 1 - Environment setup and dataset

**What:** a clean Python environment and the two NSL-KDD data files.

1. Install **Python 3.10-3.13** (python.org, tick *Add python.exe to PATH*) and **VS Code** (+ the *Python* extension).
2. Unzip `NetShield.zip` somewhere simple, e.g. `C:\Projects\NetShield`. In VS Code: *File -> Open Folder -> NetShield*.
3. Open the terminal (`Ctrl + ``) and run:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *Why a virtual environment?* It keeps this project's libraries separate from everything else on your PC. If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
4. **Dataset.** The ZIP already contains `data\KDDTrain+.txt` and `data\KDDTest+.txt`. If you ever need them again: download from the official page <https://www.unb.ca/cic/datasets/nsl.html> (or the mirror <https://github.com/defcom17/NSL_KDD>) and put them in the `data` folder with exactly those names. Expected sizes: 125,973 and 22,544 lines.
5. Check:
   ```powershell
   python -c "import streamlit, sklearn, pandas, plotly; print('imports OK')"
   ```
   Expected output: `imports OK`.

**Folder map** (what lives where): `src/` = the logic, `pages/` = one file per dashboard page, `tests/` = automatic checks, `data/` = datasets (+ your history database), `models/` = the trained model, `reports/` = results.

## PHASE 2 - Data preprocessing and feature analysis
**Files:** `src/config.py`, `src/preprocessing.py`

- `config.py` stores the 41 column names, the attack-name -> category table and a plain-English description of every column (`COLUMN_DOC`). All other files import from it.
- The raw NSL-KDD files have **no header row**, so `read_nsl_kdd()` gives them names and refuses files with the wrong number of columns.
- `clean_features()` turns bad values (text in a number column, negatives, rates above 1) into "missing"; the model pipeline later fills missing numbers with 0.
- Categorical columns (`protocol_type`, `service`, `flag`) are **one-hot encoded**: a column such as `service` becomes many 0/1 columns (`service_http`, `service_ftp`, ...), because models need numbers, and numbering the services 1,2,3 would wrongly suggest `ftp` is "bigger" than `http`.
- **Data-leakage protection:** the encoder lives inside a scikit-learn *Pipeline* and is fitted only on the training file. The `label` and `difficulty` columns are never inputs.

Try it:
```powershell
python -c "from src.preprocessing import *; from src.config import TEST_FILE; d=load_nsl_kdd(TEST_FILE); print(class_distribution(d))"
```
Expected: `{'total': 22544, 'normal': 9711, 'attack': 12833, 'by_category': {'Normal': 9711, 'DoS': 7460, 'Probe': 2421, 'R2L': 2885, 'U2R': 67}}`

## PHASE 3 - Machine learning model
**File:** `src/train_model.py` (+ `src/evaluation.py`)

A **Random Forest** is many decision trees voting together; it handles mixed feature types, needs no scaling and is hard to over-fit. **Logistic Regression** is trained as a simple baseline.

Training procedure: 5-fold *stratified* cross-validation on the training file (each fold keeps the same Normal/Attack mix) -> fit on all training data -> test **once** on `KDDTest+`.

Run (this also does Phases 4-5 evaluation):
```powershell
python -m src.train_model
```
Expected (1-2 minutes): numbered steps `[1/6] ... [6/6]`, a results table, and three saved files (`models\intrusion_model.pkl`, `reports\evaluation_results.json`, `reports\evaluation_report.png`). My run gave Random Forest accuracy 0.7872 on KDDTest+; yours should match closely.

## PHASE 4 - Rule-based detection
**File:** `src/rule_engine.py`

Each `Rule` has a name, description, condition text, assumption, configurable thresholds and a small function returning True/False per record. `RuleEngine.detect()` returns `rule_result` and `triggered_rules` (which rules fired). Example, in Python:
```python
from src.rule_engine import RuleEngine
import pandas as pd
rec = {...41 feature values...}            # see tests/conftest.py::make_record
print(RuleEngine(overrides={"SYN_FLOOD_SUSPECT": {"min_count": 50}}).detect(pd.DataFrame([rec])))
```
Rules are written from what the features *mean* (e.g. `serror_rate` = share of connections with SYN errors). A rule is only a typical symptom, never proof - which is why the evaluation exists.

## PHASE 5 - Comparative evaluation
**Files:** `src/evaluation.py`, results in `reports\evaluation_results.json`

All detectors predict the **same** 22,544 test records. Key definitions (Attack = positive): *Detection rate/recall* = attacks caught ÷ all attacks; *False-positive rate* = normal records wrongly flagged ÷ all normal; *Precision* = flagged records that really were attacks. The results are reported as they came out - the rule engine really is better on some measures (false alarms, R2L, U2R).

## PHASE 6 - Streamlit application
**Files:** `app.py`, `pages\0_...5_*.py`, `src\ui.py`, `src\charts.py`, `.streamlit\config.toml`

```powershell
streamlit run app.py
```
Your browser opens `http://localhost:8501`. How Streamlit works: it re-runs the page script from top to bottom every time you click something; data that must survive (the uploaded file) is kept in `st.session_state`.

Demo route: **Traffic Analysis** (upload `data\KDDTest+.txt`) -> **Intrusion Detection** (press *Run*) -> **Model Performance** -> **Attack Analysis** -> **Scan History** -> **Security Dashboard**. Use `sample_data\sample_traffic.csv` (300 records) for a fast demo.

If the app says *No trained model found*, run Phase 3 first (or press *Train model now* in the app).

## PHASE 7 - Database
**File:** `src/database.py`

SQLite is a database stored in one file (`data\netshield_history.db`), created automatically. *Save this analysis to history* on the Intrusion Detection page writes one row per record: time, record number, rule result, ML result, ML score, triggered rules, final result, risk (+ the dataset's own category if the file had labels). SQL uses `?` placeholders so user text can never be run as SQL. View it on **Scan History**, or in VS Code with the *SQLite Viewer* extension.

## PHASE 8 - Testing and debugging
```powershell
python -m pytest -q
```
Expected: `59 passed` (a few seconds). Individual areas:

| Command | Covers |
|---|---|
| `python -m pytest tests/test_preprocessing.py -v` | dataset loading, cleaning, labels, encoding, leakage, invalid files |
| `python -m pytest tests/test_rules.py -v` | rules on normal + attack records, thresholds, bad configuration |
| `python -m pytest tests/test_model.py -v` | training, prediction, risk table, metric formulas, SQLite, invalid input |
| `python -m pytest tests/test_app.py -v` | every Streamlit page + the whole demo flow without a browser |

**Common problems**

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: src` | run commands from the `NetShield` folder, and use `python -m src.train_model` (with `-m`) |
| `streamlit` not recognised | activate the venv: `.venv\Scripts\activate` |
| App says model missing / cannot be loaded | `python -m src.train_model` (re-create the model for *your* scikit-learn version) |
| Missing dataset file message | put the two files in `data\` with the exact names |
| Port busy | `streamlit run app.py --server.port 8502` |
| App tests skipped | train first (Phase 3) |

## PHASE 9 - Documentation and GitHub
Read `README.md` and `docs/PROJECT_REPORT.md`. To publish, follow README section 15 (`git init` ... `git push`). `.gitignore` keeps data, model and database out of the repository.

**Before you present:** run the tests and the training yourself, and re-read the *Limitations* section. Be ready to explain (1) why cross-validation (99.9%) is much higher than test accuracy (78.7%), (2) why the rule engine has fewer false alarms, and (3) that this is offline analysis of a dataset, not live monitoring.
