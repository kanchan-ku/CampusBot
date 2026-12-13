"""Train all models, tune the proposed one by 5-fold CV on TRAIN only, evaluate on held-out TEST (clean + noisy)."""
import json, random, time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report)
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline
from nlp import *
from data import TRAIN, TEST
warnings.filterwarnings("ignore")
import os; os.makedirs("results", exist_ok=True)

Xtr = [t for l, ts in TRAIN.items() for t in ts]; ytr = [l for l, ts in TRAIN.items() for t in ts]
Xte = [t for l, ts in TEST.items() for t in ts];  yte = [l for l, ts in TEST.items() for t in ts]
rng = random.Random(42); Xno = [add_noise(t, rng) for t in Xte]
json.dump({"clean": Xte, "noisy": Xno, "y": yte}, open("results/test_sets.json", "w"), indent=1)
labels = sorted(set(ytr))

# ---------- hyper-parameter tuning of the proposed model (CV on training data only)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
Xa, ya = np.array(Xtr, dtype=object), np.array(ytr)
alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; taus = [0.0, 0.2, 0.3, 0.4, 0.5]
cv = {(a, t): [] for a in alphas for t in taus}
for tri, vai in skf.split(Xa, ya):
    m = Hybrid().fit(list(Xa[tri]), list(ya[tri])); Xv = list(Xa[vai]); yv = ya[vai]
    # also validate on noisy copies so tuning rewards robustness
    rr = random.Random(1); Xv = Xv + [add_noise(t, rr) for t in Xv]; yv = np.concatenate([yv, yv])
    for a in alphas:
        P = m.proba(Xv, alpha=a); idx = P.argmax(1)
        for t in taus:
            pred = [OOS if P[i, idx[i]] < t else m.labels[idx[i]] for i in range(len(idx))]
            cv[(a, t)].append(accuracy_score(yv, pred))
cvdf = pd.DataFrame([{"alpha": a, "tau": t, "cv_acc": np.mean(v)} for (a, t), v in cv.items()])
best = cvdf.sort_values(["cv_acc", "alpha"], ascending=[False, False]).iloc[0]
print("CV grid best:\n", best.to_string()); cvdf.to_csv("results/cv_grid.csv", index=False)
ALPHA, TAU = float(best.alpha), float(best.tau)

models = [
 KeywordRule(),
 SkPipe("Naive Bayes + BoW", make_pipeline(CountVectorizer(), MultinomialNB(alpha=0.5))),
 SkPipe("TF-IDF + Logistic Regression", make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=3000))),
 SkPipe("TF-IDF + Linear SVM", make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LinearSVC(C=1.0))),
 SkPipe("LSA (SVD-100) + Logistic Regression", make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TruncatedSVD(100, random_state=0), LogisticRegression(C=20, max_iter=3000))),
 KNNRetrieval("TF-IDF nearest-question retrieval", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
 BM25(),
 Hybrid(alpha=ALPHA, tau=TAU),
]
models[-1].name = "CampusBot: word+char TF-IDF + LR (proposed)"
rows, preds = [], {}
for m in models:
    t0 = time.time(); m.fit(Xtr, ytr); ft = time.time() - t0
    for setname, X in (("clean", Xte), ("noisy", Xno)):
        t0 = time.time(); p = m.predict(X); lat = (time.time() - t0) / len(X) * 1000
        P, R, F, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        rows.append(dict(model=m.name, test=setname, accuracy=accuracy_score(yte, p), precision=P, recall=R, f1=F, train_s=ft, ms_per_query=lat))
        preds[(m.name, setname)] = p
df = pd.DataFrame(rows); df.to_csv("results/metrics.csv", index=False); print(df.round(4).to_string())

# top-3 accuracy / MRR for models with scores
def topk_mrr(m, X, y):
    S = m.scores(X); rank = []
    for s, t in zip(S, y):
        order = [m.labels[i] for i in np.argsort(-s)]; rank.append(order.index(t) + 1)
    rank = np.array(rank); return (rank <= 3).mean(), (1 / rank).mean()
extra = []
for m in models:
    for setname, X in (("clean", Xte), ("noisy", Xno)):
        t3, mrr = topk_mrr(m, X, yte); extra.append(dict(model=m.name, test=setname, top3=t3, mrr=mrr))
pd.DataFrame(extra).to_csv("results/ranking_metrics.csv", index=False); print(pd.DataFrame(extra).round(4).to_string())

# bootstrap CI for proposed + paired comparison with best baseline
prop = models[-1].name
def acc_vec(name, s): return (np.array(preds[(name, s)]) == np.array(yte)).astype(float)
bs = np.random.default_rng(0); ci = {}
for s in ("clean", "noisy"):
    a = acc_vec(prop, s); base_name = df[(df.test == s) & (df.model != prop)].sort_values("accuracy").iloc[-1].model; b = acc_vec(base_name, s)
    boots = [a[i].mean() for i in (bs.integers(0, len(a), len(a)) for _ in range(2000))]
    diffs = [(a[i] - b[i]).mean() for i in (bs.integers(0, len(a), len(a)) for _ in range(2000))]
    ci[s] = dict(acc=a.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5), best_baseline=base_name, base_acc=b.mean(),
                 diff=a.mean() - b.mean(), diff_lo=np.percentile(diffs, 2.5), diff_hi=np.percentile(diffs, 97.5))
json.dump(ci, open("results/bootstrap.json", "w"), indent=1, default=float); print(json.dumps(ci, indent=1, default=float))

# confusion matrices + per-class report for the proposed model
for s in ("clean", "noisy"):
    p = preds[(prop, s)]; cm = confusion_matrix(yte, p, labels=labels)
    plt.figure(figsize=(9, 7.5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False)
    plt.xlabel("Predicted intent"); plt.ylabel("True intent"); plt.title(f"Confusion matrix - proposed model ({s} test set)")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.savefig(f"results/confusion_{s}.png", dpi=200); plt.close()
    open(f"results/classification_report_{s}.txt", "w").write(classification_report(yte, p, labels=labels, zero_division=0, digits=3))
    pd.DataFrame(classification_report(yte, p, labels=labels, zero_division=0, output_dict=True)).T.to_csv(f"results/per_class_{s}.csv")

# comparison bar chart
pv = df.pivot(index="model", columns="test", values="accuracy").sort_values("clean")
ax = pv.plot.barh(figsize=(9, 4.8), color=["#1f77b4", "#ff7f0e"], width=0.75)
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
ax.set_xlim(0, 1.08); ax.set_xlabel("Accuracy on held-out test set"); ax.set_ylabel(""); ax.set_title("Model comparison: clean vs noisy (typo) queries")
ax.legend(title="Test set", loc="lower right"); plt.tight_layout(); plt.savefig("results/model_comparison.png", dpi=200); plt.close()

# F1 comparison
pf = df.pivot(index="model", columns="test", values="f1").loc[pv.index]
ax = pf.plot.barh(figsize=(9, 4.8), color=["#1f77b4", "#ff7f0e"], width=0.75)
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
ax.set_xlim(0, 1.08); ax.set_xlabel("Macro F1-score"); ax.set_ylabel(""); ax.set_title("Macro F1 of each model"); plt.tight_layout(); plt.savefig("results/f1_comparison.png", dpi=200); plt.close()

# per-class F1 chart (proposed)
pc = pd.read_csv("results/per_class_clean.csv", index_col=0).loc[labels, "f1-score"]
pn = pd.read_csv("results/per_class_noisy.csv", index_col=0).loc[labels, "f1-score"]
ax = pd.DataFrame({"clean": pc, "noisy": pn}).plot.bar(figsize=(9, 4.5), color=["#1f77b4", "#ff7f0e"], width=0.8)
ax.set_ylim(0, 1.05); ax.set_ylabel("F1-score"); ax.set_title("Per-intent F1 of the proposed model"); plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.savefig("results/per_class_f1.png", dpi=200); plt.close()

# alpha ablation (proposed) on test
m = models[-1]; ab = []
for a in alphas:
    for s, X in (("clean", Xte), ("noisy", Xno)):
        P = m.proba(X, alpha=a); idx = P.argmax(1)
        ab.append(dict(alpha=a, test=s, accuracy=accuracy_score(yte, [m.labels[i] for i in idx])))
ab = pd.DataFrame(ab); ab.to_csv("results/alpha_ablation.csv", index=False)
ax = ab.pivot(index="alpha", columns="test", values="accuracy").plot(marker="o", figsize=(6.5, 4)); ax.set_ylabel("Accuracy"); ax.set_xlabel("alpha (weight of Logistic Regression vs retrieval)")
ax.set_title("Ablation: LR / retrieval fusion weight"); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("results/alpha_ablation.png", dpi=200); plt.close()

# component ablation (features)
abl = []
for name, mk in {
  "Word TF-IDF only (LR)": lambda: SkPipe("w", make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=3000))),
  "Char TF-IDF only (LR)": lambda: SkPipe("c", make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), LogisticRegression(C=20, max_iter=3000))),
  "Word+Char TF-IDF (LR)  [proposed]": lambda: Hybrid(alpha=ALPHA, tau=TAU),
  "Retrieval only (word+char cosine)": lambda: Hybrid(alpha=0.0, tau=0.0),
  "LR + retrieval fusion (alpha=0.6)": lambda: Hybrid(alpha=0.6, tau=0.0),
  "Proposed + rejection threshold (tau=0.3)": lambda: Hybrid(alpha=ALPHA, tau=0.3),
}.items():
    mm = mk().fit(Xtr, ytr)
    abl.append(dict(variant=name, clean=accuracy_score(yte, mm.predict(Xte)), noisy=accuracy_score(yte, mm.predict(Xno))))
abl = pd.DataFrame(abl); abl.to_csv("results/component_ablation.csv", index=False); print(abl.round(4).to_string())

# out-of-scope detection quality of the proposed model
for s, X in (("clean", Xte), ("noisy", Xno)):
    p = preds[(prop, s)]; yt = np.array(yte) == OOS; pp = np.array(p) == OOS
    print(s, "OOS precision", (yt & pp).sum() / max(pp.sum(), 1), "recall", (yt & pp).sum() / yt.sum())

# save misclassifications for error analysis
errs = [dict(query=Xte[i] if s == "clean" else Xno[i], true=yte[i], pred=preds[(prop, s)][i], set=s)
        for s in ("clean", "noisy") for i in range(len(yte)) if preds[(prop, s)][i] != yte[i]]
pd.DataFrame(errs).to_csv("results/errors.csv", index=False); print(len(errs), "errors")
json.dump(dict(alpha=ALPHA, tau=TAU, n_train=len(Xtr), n_test=len(Xte)), open("results/config.json", "w"))

# selective prediction: confidence threshold below which the bot asks the user to rephrase (CV on train -> choose; then report on test)
oof_c, oof_ok = [], []
for tri, vai in skf.split(Xa, ya):
    mm = Hybrid(alpha=ALPHA, tau=0.0).fit(list(Xa[tri]), list(ya[tri])); P = mm.proba(list(Xa[vai]))
    oof_c += list(P.max(1)); oof_ok += list(np.array(mm.labels)[P.argmax(1)] == ya[vai])
oof_c, oof_ok = np.array(oof_c), np.array(oof_ok); Pt = models[-1].proba(Xte); Pn = models[-1].proba(Xno)
sel = []
for th in [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
    r = dict(threshold=th, cv_coverage=(oof_c >= th).mean(), cv_answered_acc=oof_ok[oof_c >= th].mean())
    for nm, P in (("clean", Pt), ("noisy", Pn)):
        keep = P.max(1) >= th; ok = np.array(models[-1].labels)[P.argmax(1)] == np.array(yte)
        r[f"{nm}_coverage"] = keep.mean(); r[f"{nm}_answered_acc"] = ok[keep].mean()
    sel.append(r)
sel = pd.DataFrame(sel); sel.to_csv("results/selective_prediction.csv", index=False); print(sel.round(3).to_string())
