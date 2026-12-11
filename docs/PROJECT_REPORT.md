# NetShield - Project Report

**NetShield: A Machine Learning-Based Network Intrusion Detection and Comparative Analysis System**
Domain: Cybersecurity - Network Security · Language: Python · Frontend: Streamlit · Dataset: NSL-KDD

All numerical results in this report come from `reports/evaluation_results.json`, produced by `python -m src.train_model`.

## 1. Abstract
Network traffic is too voluminous to inspect manually, and attacks such as Denial of Service, Probing, Remote-to-Local and User-to-Root are hidden inside it. This project builds NetShield, an interactive system that analyses recorded network connection records from the NSL-KDD dataset using two approaches: a transparent rule-based engine of eight threshold rules, and a Random Forest classifier. Both are evaluated on the same 22,544 held-out records of `KDDTest+`. The Random Forest reached 78.72% accuracy, 96.99% precision and 64.62% recall (ROC-AUC 0.961); the rule engine reached 74.63% accuracy, 97.73% precision and 56.74% recall, with the lowest false-positive rate (1.74% vs 2.65%) and better detection of R2L and U2R attacks. A hybrid that flags a record when either detector does reached 81.53% accuracy and 69.75% recall. The results are explored in a Streamlit dashboard with scan history stored in SQLite. The study shows that neither approach dominates and that unseen attack types remain the main challenge.

## 2. Functional requirements
| ID | Requirement | Where implemented |
|---|---|---|
| FR1 | Load NSL-KDD files (with or without header) and validate them | `preprocessing.read_nsl_kdd` |
| FR2 | Clean invalid values, encode categorical features, create binary and category labels | `preprocessing.py` |
| FR3 | Detect attacks with configurable, documented rules and report which rules fired | `rule_engine.py` |
| FR4 | Train, save and load a Random Forest; show feature importance | `train_model.py`, `prediction.py` |
| FR5 | Compare rule-based and ML detection on the same test records with standard metrics | `evaluation.py`, Model Performance page |
| FR6 | Let the user upload a dataset, select records and run both detectors | Traffic Analysis, Intrusion Detection pages |
| FR7 | Assign a Low/Medium/High risk category by a documented rule | `prediction.classify_risk` |
| FR8 | Show attack analysis per category (DoS, Probe, R2L, U2R) | Attack Analysis page |
| FR9 | Store and browse analysis history | `database.py`, Scan History page |
| FR10 | Reject invalid input with a clear message | all loaders, tests |

## 3. Non-functional requirements
| Quality | Requirement / how it is met |
|---|---|
| Reproducibility | fixed random seed (42); metrics computed from real predictions; no hard-coded results |
| No data leakage | encoders/imputers fitted inside a Pipeline on `KDDTrain+` only; `KDDTest+` untouched until final evaluation; `label` and `difficulty` never used as inputs |
| Consistency | training and app use the same saved Pipeline and the same `prepare_features` function |
| Usability | sidebar navigation, plain-language explanations, clear alerts |
| Performance | rule engine is vectorised (≈1 µs/record in batch); Random Forest ≈5.5 µs/record in batch; the full test file is analysed in under a few seconds |
| Portability | runs locally on Windows with VS Code, pure-Python dependencies |
| Privacy | only verdicts, rule names and risk are stored; NSL-KDD contains no IP addresses or payloads |
| Security | parameterised SQL (tested against an injection string); no credentials or network calls |
| Maintainability | modular `src/` package, 59 automated tests |

## 4. System architecture

```mermaid
flowchart TB
    subgraph Presentation
      A[app.py navigation] --> P0[Security Dashboard]
      A --> P1[Traffic Analysis]
      A --> P2[Intrusion Detection]
      A --> P3[Model Performance]
      A --> P4[Attack Analysis]
      A --> P5[Scan History]
    end
    subgraph Logic[src/]
      PRE[preprocessing]
      RE[rule_engine]
      PR[prediction]
      EV[evaluation]
      DB[database]
    end
    subgraph Storage
      M[(intrusion_model.pkl)]
      R[(evaluation_results.json)]
      S[(netshield_history.db)]
      D[(KDDTrain+ / KDDTest+)]
    end
    P1 --> PRE
    P2 --> PR
    PR --> PRE
    PR --> RE
    PR --> M
    P3 --> R
    P2 --> DB
    P5 --> DB
    DB --> S
    TR[train_model.py] --> D
    TR --> M
    TR --> R
    TR --> EV
```

## 5. Data flow

```mermaid
flowchart LR
    F[NSL-KDD file<br/>upload] --> V{valid?<br/>41-43 columns}
    V -- no --> E[error message]
    V -- yes --> C[clean values<br/>names, ranges, text]
    C --> L[derive labels<br/>if label present]
    C --> X[41 features]
    X --> RB[Rule engine]
    X --> ML[Pipeline: impute + one-hot + Random Forest]
    RB --> J[combine:<br/>Attack if either flags]
    ML --> J
    J --> RK[risk: Low / Medium / High]
    RK --> UIo[tables and charts]
    RK --> SQ[(SQLite history)]
    L --> CMP[compare with true labels<br/>metrics and matrices]
```

## 6. Methodology
1. **Data.** `KDDTrain+` (125,973 records; 67,343 normal, 58,630 attack) for fitting; `KDDTest+` (22,544; 9,711 normal, 12,833 attack) for the final test. No missing values were found in either file; none of the 148,517 records were removed.
2. **Preprocessing.** Raw files have no header, so official names are assigned. Numeric fields are coerced and range-checked (rates in 0-1, no negatives); text fields are stripped and lower-cased. `protocol_type`, `service` and `flag` are one-hot encoded, with unseen categories ignored. Missing numeric values would be filled with 0 *inside* the pipeline. `num_outbound_cmds` is constant 0 in NSL-KDD and is kept (harmless).
3. **Labels.** 39 attack names map to DoS, Probe, R2L and U2R (the mapping includes the test-only attacks). Target = Normal (0) / Attack (1); original names stay available for category analysis.
4. **Validation.** 5-fold stratified cross-validation on the training file (accuracy 99.89% ± 0.01%) gives an optimistic estimate of familiar-traffic performance. The final model is then fitted on all training data and scored once on `KDDTest+`.
5. **Rules.** Eight rules were written from the documented meaning of the features and sanity-checked on the training file only (thresholds: e.g. `serror_rate >= 0.8 AND count >= 20`). No threshold was tuned on `KDDTest+`.
6. **Comparison.** Rules, Random Forest, Logistic Regression and the hybrid all predict the same 22,544 test records; metrics are computed from those predictions.

## 7. Algorithms
**Random Forest** (Breiman, 2001) builds many decision trees, each on a bootstrap sample of the records and considering a random subset of features at each split. Each tree votes; the share of trees voting "attack" is the model's attack score and a score ≥ 0.5 means "Attack". Averaging many decorrelated trees reduces over-fitting compared with a single tree and needs no feature scaling. Here: 100 trees, seed 42.

**Logistic Regression** (baseline) models the log-odds of "attack" as a weighted sum of scaled features; it is fast and interpretable but can only draw linear boundaries.

**Rule-based detection** applies IF-THEN conditions. Rule set:

| Rule | Condition | Aimed at |
|---|---|---|
| SYN_FLOOD_SUSPECT | `serror_rate >= 0.8` and `count >= 20` | DoS |
| ICMP_ECHO_FLOOD | icmp, service `ecr_i`, `srv_count >= 100` | DoS |
| LAND_ATTACK | `land = 1` | DoS |
| MALFORMED_PACKET | `wrong_fragment >= 1` or `urgent >= 1` | DoS |
| PORT_SCAN_SUSPECT | `diff_srv_rate >= 0.5` and `count >= 5` | Probe |
| REJECTED_CONNECTION_BURST | `rerror_rate >= 0.8` and `count >= 5` | Probe |
| FAILED_LOGIN_ATTEMPTS | `num_failed_logins >= 1` | R2L |
| PRIVILEGE_ESCALATION_INDICATORS | `root_shell = 1` or `su_attempted >= 1` or `num_shells >= 1` | U2R |

*Assumption:* each condition is a typical symptom of the named attack, not proof. On `KDDTest+` the share of fired records that really were attacks ranged from 100% (SYN flood, ICMP flood, land) down to 52.7% (malformed packet).

**Metrics.** With attack = positive: precision = TP/(TP+FP); recall = detection rate = TP/(TP+FN); F1 = harmonic mean; FPR = FP/(FP+TN); FNR = FN/(FN+TP); ROC-AUC from the forest's scores (rule output is yes/no, so no AUC).

**Risk.** High = both detectors say attack and score ≥ 0.80; Medium = one detector says attack; Low = none. The score is model confidence, not a real-world probability.

## 8. Results and discussion
| Detector | Acc. | Prec. | Recall | F1 | FPR | FNR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-based | 74.63% | 97.73% | 56.74% | 71.80% | 1.74% | 43.26% | n/a |
| Random Forest | 78.72% | 96.99% | 64.62% | 77.57% | 2.65% | 35.38% | 0.961 |
| Logistic Regression | 75.35% | 91.74% | 62.32% | 74.22% | 7.41% | 37.68% | 0.793 |
| Hybrid (either) | 81.53% | 96.94% | 69.75% | 81.13% | 2.91% | 30.25% | n/a |

Detection time (batch of 22,544, median of 3): rules 0.024 s, Random Forest 0.124 s, Logistic Regression 0.031 s, hybrid 0.148 s (hardware-dependent).

**Per category** (detection rate): DoS 77.7% rules / 83.8% RF; Probe 40.1% / 77.4%; R2L 16.6% / 5.3%; U2R 55.2% / 14.9%.

**Discussion**
- *Random Forest* wins on accuracy, F1 and recall, particularly for Probe and DoS attacks it saw many examples of in training (e.g. neptune 99.96%, satan 99.86%, portsweep 100%).
- *Rules* have the fewest false alarms and win on R2L and U2R: `guess_passwd` is detected 37.9% by rules but 0% by the forest, because failed-login counts are an explicit rule while the forest had only 53 `guess_passwd` examples. Rules also react to a few attack types regardless of training data (apache2: 86.7% rules vs 70.3% RF), but fail where no rule exists (e.g. `back`: 0.8% vs 97.5%).
- *Unseen attacks* are hard for both: of 3,750 attack records whose type is absent from training, the forest detects 35.1% and the rules 24.3%.
- *Cross-validation vs test.* CV accuracy of 99.89% versus 78.72% on `KDDTest+` demonstrates that random splits within one file overestimate real-world performance when the attack mix changes.
- *Hybrid.* Flagging a record if either detector fires raises recall to 69.75% for only 0.26 points more false-alarm rate than the forest alone, showing the methods are complementary.
- *Logistic Regression* is the weakest baseline (7.41% FPR), supporting the use of a non-linear model.
- Both approaches still miss roughly one third to one half of attacks; neither would be sufficient on its own in practice.

## 9. Conclusion
NetShield demonstrates a complete, reproducible workflow for comparing rule-based and machine-learning intrusion detection on NSL-KDD. Using identical held-out data, the Random Forest gave the best overall accuracy and recall among single detectors, while the rule engine produced fewer false alarms and was better on rare R2L/U2R attacks; a combined policy outperformed either alone. The main lesson is that evaluation protocol matters: high cross-validation scores concealed a large drop on genuinely new attack types.

## 10. Future scope
Class-weighted or cost-sensitive training for rare attacks; hyper-parameter search with a separate validation split; gradient boosting and deep models; explainability (SHAP) for each alert; automated threshold tuning for rules; modern datasets (CIC-IDS2017, UNSW-NB15) and a flow extractor so real captured traffic can be analysed; alert export and role-based access.

## 11. References
See the reference list in the [README](../README.md#16-references) (Tavallaee et al. 2009 for NSL-KDD; UNB NSL-KDD page; KDD Cup 1999 archive; Breiman 2001; Pedregosa et al. 2011; NIST SP 800-94; McHugh 2000; Sommer & Paxson 2010).
