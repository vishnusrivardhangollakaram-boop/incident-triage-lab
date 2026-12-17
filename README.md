# Incident Triage Lab

An explainable machine-learning prototype for IT service desks. Given the structured fields available when an incident opens, it suggests one of four priorities and estimates the probability of breaching an SLA.

| Surface | Open or run |
| --- | --- |
| Streamlit web demo | [Incident Triage Lab](https://incident-triage-lab.streamlit.app/) |
| Windows desktop | [GitHub releases](https://github.com/vishnusrivardhangollakaram-boop/incident-triage-lab/releases). Download the Windows x64 executable. |
| macOS desktop | [GitHub releases](https://github.com/vishnusrivardhangollakaram-boop/incident-triage-lab/releases). Download the Apple Silicon or Intel ZIP, unzip it, and open the app. |

Both apps use the same fitted models and input validator. Choose a sample or fill in the opening details, then select **Assess incident**. The assessment shows priority scores, calibrated SLA probability, the review threshold and signed SHAP contributions. You can save a machine-readable prediction. Tkinter also accepts a JSON request file or a previously exported result. Sample cases are illustrative combinations of anonymized UCI codes.

Desktop builds work offline after download. They are unsigned for Windows and ad hoc-signed for macOS, without developer notarization. The operating system may require approval under its local app security settings.

## Run from source

Use Python 3.12. For Tkinter use a Python installation with Tcl/Tk. On Windows and macOS the official python.org installers provide it. On Linux install your distribution's Tkinter package if necessary.

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python desktop_app.py
python -m streamlit run streamlit_app.py
python -m unittest -v
```

For desktop only, install `requirements-model.txt` in place of `requirements.txt`. To build on a target OS, install `pyinstaller==6.16.0` and run `python -m PyInstaller --noconfirm --clean desktop.spec`. The repository workflow builds separately for Windows x64, Apple Silicon and Intel Mac, and runs the packaged inference smoke test on each runner.

## Reproduce training

```sh
python -m pip install -r requirements-train.txt
python train.py
# If the official CSV is already available:
python train.py --csv /path/to/incident_event_log.csv
```

The script retrieves the official UCI archive and verifies its SHA-256 checksum when a CSV path is omitted. It writes `incident_models.joblib` and `evaluation.json`. The demo reads the bundled model directly. Use model bundles from this trusted repository. The full training data is available from UCI.

## Final experiment

The benchmark starts with 141,712 events across 24,918 incidents. It removes exact duplicates, validates timestamps and labels, and excludes five impossible feature events. It takes features from the first valid event and the labels from the last Closed event. The precise feature allowlist excludes outcome, assignment and lifecycle fields. The priority model omits impact and urgency, which determine recorded priority. SLA model candidates compare field sets with and without those inputs. The separate staff-code ablation is used only to quantify the effect on priority performance. Staff and caller codes do not enter either deployed model.

The latest 4,984 openings form the untouched test set. Three expanding folds tune candidates by mean macro-F1 (priority) or average precision (SLA). For each fit, the training label had to be available by the fit cutoff. Validation labels had to be available before final model fitting. The deployed models fit 13,631 incidents, and 2,062 later incidents with outcomes available by the test cutoff support SLA sigmoid calibration and F1 threshold selection. Late-closing incidents are underrepresented in those eligibility windows. This stricter design and the deployment feature choices differ from the dissertation draft’s preliminary baselines.

| Task and candidate | Validation | Holdout |
| --- | ---: | ---: |
| Priority majority baseline | 0.245 | 0.243 |
| Priority XGBoost, deployed | 0.278 | 0.245 |
| Priority random forest, ticket fields | 0.273 | 0.267 |
| Priority random forest, staff-code ablation | 0.397 | 0.370 |
| SLA majority baseline | 0.082 | 0.230 |
| SLA random forest with impact and urgency, deployed | 0.271 | 0.454 |
| SLA XGBoost with impact and urgency | 0.240 | 0.463 |

Priority metrics are macro-F1. SLA metrics are average precision, the step-weighted summary of the precision–recall curve. The selected models were chosen using validation scores only, with a 0.005 tolerance for a simpler candidate. Priority XGBoost has 3.9% precision and 48.3% recall for Critical tickets on the holdout. The SLA model’s Brier score is 0.197. At the 13.7% threshold, its breach precision is 64.3% and recall is 12.4%. On the 4,715 Moderate tickets its average precision is 0.350, compared with a 0.213 breach prevalence. The benchmark includes class reports, confusion matrices and monthly outcomes in `evaluation.json`.

SHAP is estimated with feature permutations over complete original fields and eight training reference rows. The contributions add up to the change from the reference score. They explain model behavior rather than causes. The global summary averages absolute contributions over 72 holdout incidents per task. Priority values are class-weighted model scores. SLA calibration is fitted before the holdout and may drift as breach prevalence changes.

An analyst makes the final decision. This dataset covers one organization and has no ticket text. Some first logged events already show an active or resolved state. Class imbalance and historical SLA policies limit the conclusions.

## Data attribution

Amaral, C. A. L., Fantinato, M., and Peres, S. M. (2018). [Incident management process enriched event log](https://doi.org/10.24432/C57S4H), UCI Machine Learning Repository. Source data licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The preprocessing and experiments described here derive from that data.
