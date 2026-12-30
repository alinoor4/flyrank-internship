# work/ — Capstone Workspace & Deliverables

This directory contains the completed experiment notebooks, visualizations, data exports, and research reports for **Ali Noor's FlyRank ML Internship Capstone (Lane 1: Ranking Signal Analysis & Opportunity Scoring)**.

---

## Workspace Layout

```text
work/
├── index.html                  # Local mirror of the published research paper
├── build_page_data.py          # Rebuilds the results from the CSV and fills in the page
├── capstone_report.md          # 8-section research report matching internship rubric
├── capstone_report_template.md # Original grading template reference
├── notebooks/                  # All 10 completed assignment and capstone notebooks
│   ├── w01_research_question.ipynb
│   ├── w02_ml_task_framing.ipynb
│   ├── w03_data_contract.ipynb
│   ├── w03_feature_leakage_check.ipynb
│   ├── w04_signal_audit.ipynb
│   ├── w04_baseline_score.ipynb
│   ├── w05_model.ipynb
│   ├── w06_validation_audit.ipynb
│   ├── w07_action_playbook.ipynb
│   └── capstone.ipynb
├── figures/                    # Publication-grade PNG & SVG charts
│   ├── action_mix.png / .svg
│   ├── reason_codes.png / .svg
│   ├── cost_value_curve.png / .svg
│   └── model_vs_baseline_queue.png / .svg
└── outputs/                    # Scored queue CSV and playbook summary metrics
    ├── ranked_action_queue.csv
    └── w07_playbook_summary.json
```

---

## Assignment Notebook Index

| Notebook | Milestone | Colab Badge | Status |
|---|---|---|---|
| `notebooks/w01_research_question.ipynb` | ML-02 (Question & Framing) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w01_research_question.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w02_ml_task_framing.ipynb` | ML-03 (Task & Target) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w02_ml_task_framing.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w03_data_contract.ipynb` | ML-04 (Data Contract) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w03_data_contract.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w03_feature_leakage_check.ipynb` | ML-05 (Leakage Check) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w03_feature_leakage_check.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w04_signal_audit.ipynb` | ML-06 (Signal Audit) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w04_signal_audit.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w04_baseline_score.ipynb` | ML-07 (Baseline Score) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w04_baseline_score.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w05_model.ipynb` | ML-08 (Model Training) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w05_model.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w06_validation_audit.ipynb` | ML-09 (Validation Audit) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w06_validation_audit.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/w07_action_playbook.ipynb` | ML-10 (Action Playbook) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/w07_action_playbook.ipynb?flush_cache=true) | ✅ Complete |
| `notebooks/capstone.ipynb` | ML-11 (Capstone Synthesis) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alinoor4/flyrank-internship/blob/main/work/notebooks/capstone.ipynb?flush_cache=true) | ✅ Complete |

---

## Research Deliverables

- **Live Research Paper:** [https://alinoor4.github.io/flyrank-internship/](https://alinoor4.github.io/flyrank-internship/) (Configured in `../submission/paper_url.txt`)
- **Full Capstone Markdown Report:** [`capstone_report.md`](capstone_report.md)
- **Data Source Credit:** Built on the [FlyRank](https://flyrank.ai/) ML Internship dataset.
