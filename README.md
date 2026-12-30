<img src="logo.svg" width="56" alt="">

# Which pages should an editor fix first?

A machine learning project that ranks web pages for editorial review. It looks at one month of search data and guesses which pages will get at least 5 clicks in the next 30 days.

**[Open the interactive page](https://alinoor4.github.io/flyrank-internship/)** to score a page with the real model, plan a sprint, and see where it fails.

## Results

The data is 10,000 anonymized pages from 30 websites. The models trained on 22 sites and were tested on the other 8, where 20% of pages got 5 or more clicks.

| Order pages by | Top 50 that got 5+ clicks | ROC-AUC |
|---|---|---|
| Simple rule | 86% | 0.910 |
| Past clicks | 100% | 0.956 |
| **Gradient boosting** | **100%** | **0.961** |

- Sorting by past clicks is almost as good as the model, so most of the signal is in last month's traffic.
- The model shows which pages are likely to get clicks. It doesn't show that editing them brings more.

## Run it

```bash
git clone https://github.com/alinoor4/flyrank-internship.git
cd flyrank-internship
pip install -r requirements.txt
python work/build_page_data.py
```

This rebuilds the page's model, queue and charts from the CSV in `data/raw/`, and stops if they don't match the published results.

## Where things are

- `index.html`: the interactive page
- `work/notebooks/`: weekly notebooks, ending in `capstone.ipynb`
- `work/capstone_report.md`: the written report
- `data/raw/`: the anonymized dataset

Made by Ali Noor for the [FlyRank](https://flyrank.ai/) machine learning internship, using FlyRank's anonymized data. [MIT License](LICENSE).
