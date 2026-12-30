"""Recompute the capstone run from the bundled CSV and write its numbers into the page.

    python work/build_page_data.py

Stops if the results no longer match the published tables. Needs only pandas and scikit-learn.
"""
import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]


def load():
    r = pd.read_csv(ROOT / "data/raw/content_refresh_anonymized.csv")
    r = r[r.impressions_prev_30d >= 50].head(10000).reset_index(drop=True)
    d = pd.DataFrame({
        "id": r.content_id, "client": r.client_id, "type": r.content_type, "words": r.word_count,
        "imp": r.impressions_prev_30d, "clk": r.clicks_prev_30d, "pos": r.avg_position,
        "imp_next": r.impressions_last_30d, "clk_next": r.clicks_last_30d,
    })
    d["ctr"] = d.clk / d.imp * 100
    d["hit"] = (d.clk_next >= 5).astype(int)
    d["rule"] = (np.log1p(d.imp) * np.where((d.pos > 3) & (d.pos <= 30), 1.5, 1.0)
                 * np.where(d.ctr < 1, 1.3, 1.0))
    # The CSV has no query counts, so the notebook fills two constant columns. They carry no signal,
    # but the random forest's feature sampling depends on them being there.
    x = pd.concat([d[["imp", "clk", "pos", "ctr"]], d.words.fillna(0).rename("words"),
                   d.words.notna().rename("has_words")], axis=1)
    x["queries"], x["has_queries"] = 5, 1
    x = pd.concat([x, pd.get_dummies(d.type)], axis=1).astype(float)
    return d, x


def action(p):
    if 3 < p.pos <= 30 and p.imp >= 100 and p.prob >= 0.5:
        return "STRIKING_DISTANCE_HIGH_OPS", 1.5
    if p.pos <= 10 and p.ctr < 1 and p.imp >= 100:
        return "LOW_CTR_OPPORTUNITY", 1.0
    if p.imp >= 500 and p.words < 1000:
        return "THIN_CONTENT_HIGH_IMP", 3.0
    if p.prob >= 0.6 and p.imp >= 200:
        return "DECAY_REFRESH_CANDIDATE", 2.0
    return "MONITOR_ONLY", 0.2


def nest(t, i=0):
    """A tree as [feature, threshold, left, right]; a leaf is its value."""
    if t.children_left[i] < 0:
        return float(f"{t.value[i][0][0]:.6g}")
    # Thresholds keep full precision: some sit within 1e-11 of a real page's value.
    return [int(t.feature[i]), float(t.threshold[i]),
            nest(t, t.children_left[i]), nest(t, t.children_right[i])]


def build():
    d, x = load()
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
                      .split(d, d.hit, d.client))
    scaler = StandardScaler().fit(x.iloc[train])
    xs, v = scaler.transform(x), d.iloc[val]

    models = {
        "Logistic regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42),
    }
    by_clicks = d.clk + d.imp / 1e7  # past clicks, ties broken by impressions
    scores = {"Sort by past clicks": by_clicks[val], "Simple rule": d.rule[val]}
    for name, m in models.items():
        scores[name] = m.fit(xs[train], d.hit[train]).predict_proba(xs[val])[:, 1]

    def grade(s):
        # The notebook's own sort: the decision tree has many tied scores, so tie order matters.
        top = v.assign(s=np.asarray(s)).sort_values("s", ascending=False).hit.values
        return [round(float(n), 4) for n in (top[:10].mean(), top[:20].mean(), top[:50].mean(),
                                             roc_auc_score(v.hit, s), average_precision_score(v.hit, s))]
    results = {k: grade(s) for k, s in scores.items()}

    gb = models["Gradient boosting"]
    d["prob"] = gb.predict_proba(xs)[:, 1]
    lo, hi = d.rule.min(), d.rule.max()
    d["score"] = 60 * d.prob + 40 * (d.rule - lo) / (hi - lo)
    acts = d.apply(action, axis=1)
    d["code"], d["hours"] = acts.str[0], acts.str[1]

    def curve(frame, key):
        q = frame.loc[key[frame.index].sort_values(ascending=False, kind="stable").index]
        ks = range(0, 501, 5)
        cum = q[["clk_next", "hit", "hours"]].cumsum()
        return [[0 if k == 0 else round(float(cum[c].iloc[k - 1]), 1) for k in ks] for c in cum]
    scopes = {
        name: {"pages": len(f), "clicks": int(f.clk_next.sum()), "hits": int(f.hit.sum()),
               "hours": round(float(f.hours.sum()), 1),
               "queue": curve(f, d.score), "past": curve(f, by_clicks), "rule": curve(f, d.rule)}
        for name, f in (("all", d), ("unseen", d.iloc[val]))
    }

    # The page's square grid: held-out pages in a random order, plus each ranking as positions.
    mix = np.random.default_rng(42).permutation(len(val))

    def ranks(s):
        out = np.empty(len(val), "<u2")
        out[np.argsort(-np.asarray(s)[mix], kind="stable")] = np.arange(len(val))
        return base64.b64encode(out.tobytes()).decode()

    queue = d.sort_values("score", ascending=False)
    page = {
        "names": ["First 10", "First 20", "First 50", "ROC-AUC", "PR-AUC"],
        "base": round(float(v.hit.mean()), 4),
        "results": results,
        "scopes": scopes,
        "grid": {"hits": "".join(map(str, v.hit.values[mix])),
                 "rule": ranks(scores["Simple rule"]), "past": ranks(scores["Sort by past clicks"]),
                 "model": ranks(scores["Gradient boosting"])},
        "queue": [[p.id[8:], int(p.imp), int(p.clk), float(p.pos), None if pd.isna(p.words) else int(p.words),
                   round(p.score, 1), round(p.prob, 3)] for p in queue.head(10).itertuples()],
        "model": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                  "prior": float(np.log(d.hit[train].mean() / (1 - d.hit[train].mean()))),
                  "rate": 0.05, "lo": float(lo), "hi": float(hi),
                  "trees": [nest(e[0].tree_) for e in gb.estimators_]},
    }
    check(page, d)
    # Figures quoted in the page's text.
    no_pos = np.delete(xs, x.columns.get_loc("pos"), axis=1)
    refit = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
    auc = roc_auc_score(v.hit, refit.fit(no_pos[train], d.hit[train]).predict_proba(no_pos[val])[:, 1])
    top, past = queue.head(50), d.loc[by_clicks.sort_values(ascending=False).index[:50]]
    quoted = (round(auc, 4), top.index.isin(train).mean(), round(top.ctr.median(), 2), round(past.ctr.median(), 2))
    assert quoted == (0.9599, 0.92, 0.21, 0.82), quoted
    return page, d, x


def check(page, d):
    published = json.loads((ROOT / "work/outputs/w05_model_metrics.json").read_text())
    alias = {"Rule Baseline (Week 4)": "Simple rule"}
    for row in published:
        name = alias.get(row["Model"], row["Model"].split(" (")[0].capitalize())
        want = [float(row[c].split()[0]) for c in ("Precision@10", "Precision@20", "Precision@50", "ROC-AUC", "PR-AUC")]
        assert page["results"][name] == want, (name, page["results"][name], want)
    clicks, _, hours = page["scopes"]["all"]["queue"]
    got = [(clicks[k // 5], hours[k // 5]) for k in (10, 20, 50, 100, 500)]
    assert got == [(1974, 15), (3280, 30), (7460, 75), (11513, 150), (28687, 750)], got
    assert d.code.value_counts().to_dict() == {
        "MONITOR_ONLY": 5409, "LOW_CTR_OPPORTUNITY": 2403,
        "STRIKING_DISTANCE_HIGH_OPS": 2091, "DECAY_REFRESH_CANDIDATE": 97}


if __name__ == "__main__":
    data = json.dumps(build()[0], separators=(",", ":"))
    src = ROOT / "index.html"
    html, n = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                      lambda m: m[1] + data + m[2], src.read_text(encoding="utf-8"), flags=re.S)
    assert n == 1, "index.html needs exactly one data block"
    for out in (src, ROOT / "work/index.html"):
        out.write_text(html, encoding="utf-8", newline="\n")
    print(f"Matches the published tables. Wrote {len(data) / 1024:.0f} KB of data into both pages.")
