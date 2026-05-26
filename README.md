# CAR T FM Clinical Decision-Support Agent

A Streamlit web application for predicting B-cell aplasia (BCA) outcome in CAR T-cell therapy patients. Given a patient's pre-infusion CAR T product, the agent uses single-cell foundation model (scGPT fine-tuned) cell type proportions to estimate the probability of sustained B-cell aplasia — a surrogate marker of durable CAR T efficacy — via leave-one-out cross-validated logistic regression. The cohort is drawn from Bai et al. 2024, *Nature* (GSE262072, N = 33).

This repository accompanies a Nature Communications manuscript: **[CITATION TO BE ADDED UPON PUBLICATION]**

> **For research use only.** This tool is not validated for clinical decision-making and must not be used to guide patient care.

---

## Installation

```bash
git clone https://github.com/<your-org>/carT-clinical-agent.git
cd carT-clinical-agent
pip install -r requirements.txt
```

Python ≥ 3.10 is recommended.

---

## Usage

```bash
streamlit run app.py
```

The app has three pages:

| Page | Description |
|------|-------------|
| **Patient Analysis** | Select a patient and run composition analysis, LOOCV-based outcome prediction, cell type enrichment relative to outcome groups, and download a PDF report. |
| **Cohort LOOCV** | Run leave-one-out cross-validation across the full cohort for a chosen model and condition; displays ROC curve, confusion matrix, and per-patient predictions. |
| **Biomarker Reference** | Browse pre-computed Spearman ρ and AUC statistics for all 17 cell types, with an adjustable FDR filter and lollipop effect-size chart. |

---

## Repository structure

```
carT-clinical-agent/
├── app.py                  # Streamlit application (all three pages)
├── utils/
│   ├── stats.py            # Prediction loading and proportion computation
│   ├── loocv.py            # LOOCV logistic regression pipeline
│   └── report.py           # PDF report generation
├── data/
│   ├── predictions/        # Per-cell scGPT-FT prediction CSVs (one per BCA group × condition)
│   ├── stats/              # Pre-computed AUC and Spearman ρ statistics CSVs
│   └── cohort_metadata.csv # Patient IDs and BCA group labels
├── requirements.txt
└── LICENSE
```

---

## Data

The agent consumes pre-computed per-cell scGPT-FT prediction CSVs stored in `data/predictions/`. These files were produced by an upstream fine-tuning and inference pipeline that is archived separately:

**DOI: [10.5281/zenodo.20389574](https://doi.org/10.5281/zenodo.20389574)**

The source single-cell dataset is publicly available under accession **GSE262072** (Bai et al. 2024, *Nature*).

---

## License

MIT — see [LICENSE](LICENSE).
