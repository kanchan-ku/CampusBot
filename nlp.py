"""Core NLP components of CampusBot: preprocessing, models, chatbot engine."""
import re, math, random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import normalize
from data import ANSWERS

OOS = "out_of_scope"

STOP = set("""a an the is are am was were be been to of in on at for from by with and or if it its this that these those
i me my we our you your he she they them their do does did can could would should will shall may might please tell
what which who whom how when where why there here as so than then also any some about into over up down out""".split())
# words that carry intent in a helpdesk setting although they look like stopwords
KEEP = {"last", "no", "not", "before", "after", "more", "less", "free"}

def stem(w):
    """Light suffix stripper (Porter-like subset); NLTK was not installable offline."""
    for suf in ("ations", "ation", "ingly", "ness", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w

def preprocess(text):
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    toks = [w for w in t.split() if (w not in STOP or w in KEEP)]
    return " ".join(stem(w) for w in toks)

def add_noise(text, rng, p=0.3):
    """Inject typing errors (swap / drop / duplicate a char) into ~p of long words."""
    out = []
    for w in text.split():
        if len(w) > 4 and rng.random() < p:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "drop", "dup"])
            if op == "swap": w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "drop": w = w[:i] + w[i + 1:]
            else: w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)

# ---------------------------------------------------------------- models
class Base:
    name = "base"
    def fit(self, X, y):
        self.labels = sorted(set(y)); self.l2i = {l: i for i, l in enumerate(self.labels)}
        return self._fit(X, y)
    def predict(self, X):
        return [self.labels[i] for i in self.scores(X).argmax(1)]

class KeywordRule(Base):
    """Rule-based baseline: Jaccard overlap between query and per-intent keyword bag."""
    name = "Keyword rule (Jaccard)"
    def _fit(self, X, y):
        from collections import Counter, defaultdict
        df = Counter(); bags = defaultdict(Counter)
        for t, l in zip(X, y):
            for w in set(preprocess(t).split()): bags[l][w] += 1
        for l in bags:
            for w in bags[l]: df[w] += 1
        # keep words that are frequent in the intent but rare across intents
        self.kw = {l: {w for w, c in bags[l].items() if c >= 2 and df[w] <= 2} for l in self.labels}
        return self
    def scores(self, X):
        S = np.zeros((len(X), len(self.labels)))
        for i, t in enumerate(X):
            q = set(preprocess(t).split())
            for l in self.labels:
                k = self.kw[l]; S[i, self.l2i[l]] = len(q & k) / (len(q | k) or 1)
        S[:, self.l2i[OOS]] += 1e-6  # default to out_of_scope when nothing matches
        return S

class SkPipe(Base):
    def __init__(self, name, pipe): self.name, self.pipe = name, pipe
    def _fit(self, X, y): self.pipe.fit([preprocess(t) for t in X], y); return self
    def scores(self, X):
        Xp = [preprocess(t) for t in X]
        if hasattr(self.pipe, "predict_proba"): return self.pipe.predict_proba(Xp)
        return self.pipe.decision_function(Xp)

class KNNRetrieval(Base):
    """FAQ-retrieval style: cosine similarity of query with every stored question; class score = max."""
    def __init__(self, name, vec, k=1): self.name, self.vec, self.k = name, vec, k
    def _fit(self, X, y):
        self.M = self.vec.fit_transform([preprocess(t) for t in X]); self.y = np.array([self.l2i[l] for l in y]); return self
    def scores(self, X):
        sim = (self.vec.transform([preprocess(t) for t in X]) @ self.M.T).toarray()
        S = np.zeros((len(X), len(self.labels)))
        for c in range(len(self.labels)):
            s = np.sort(sim[:, self.y == c], axis=1)[:, ::-1][:, : self.k]
            S[:, c] = s.mean(1)
        return S

class BM25(Base):
    name = "BM25 retrieval"
    def __init__(self, k1=1.5, b=0.75): self.k1, self.b = k1, b
    def _fit(self, X, y):
        self.docs = [preprocess(t).split() for t in X]; self.y = np.array([self.l2i[l] for l in y])
        self.avg = np.mean([len(d) for d in self.docs]); N = len(self.docs)
        df = {}
        for d in self.docs:
            for w in set(d): df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (N - n + .5) / (n + .5)) for w, n in df.items()}
        return self
    def scores(self, X):
        S = np.zeros((len(X), len(self.labels)))
        for i, t in enumerate(X):
            q = preprocess(t).split(); sc = np.zeros(len(self.docs))
            for j, d in enumerate(self.docs):
                dl = len(d)
                for w in q:
                    f = d.count(w)
                    if f: sc[j] += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            for c in range(len(self.labels)): S[i, c] = sc[self.y == c].max()
        return S

def _softmax(S, T):
    Z = S / T; Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)

class Hybrid(Base):
    """Proposed model: word+char TF-IDF Logistic Regression  +  nearest-question retrieval, fused by weight alpha;
    low-confidence queries are rejected to out_of_scope using threshold tau."""
    name = "CampusBot hybrid (proposed)"
    def __init__(self, alpha=0.6, tau=0.0, C=20, T=0.1):
        self.alpha, self.tau, self.C, self.T = alpha, tau, C, T
    def _vec(self):
        return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
    def _fit(self, X, y):
        Xp = [preprocess(t) for t in X]
        self.vec = self._vec(); F = self.vec.fit_transform(Xp)
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(F, y)
        self.F = normalize(F); self.y = np.array([self.l2i[l] for l in y]); return self
    def components(self, X):
        F = normalize(self.vec.transform([preprocess(t) for t in X]))
        P = self.lr.predict_proba(F)
        sim = (F @ self.F.T).toarray(); R = np.zeros_like(P)
        for c in range(len(self.labels)): R[:, c] = sim[:, self.y == c].max(1)
        return P, _softmax(R, self.T)
    def proba(self, X, alpha=None):
        a = self.alpha if alpha is None else alpha
        P, R = self.components(X); return a * P + (1 - a) * R
    def scores(self, X): return self.proba(X)
    def predict(self, X):
        P = self.proba(X); idx = P.argmax(1); out = [self.labels[i] for i in idx]
        return [OOS if P[i, idx[i]] < self.tau else out[i] for i in range(len(out))]

# ---------------------------------------------------------------- chatbot
CLARIFY_THRESHOLD = 0.25   # chosen from 5-fold CV on training data (see results/selective_prediction.csv)

class CampusBot:
    """Dialogue engine: intent detection -> FAQ answer, with a 'please rephrase' fallback for low confidence."""
    def __init__(self, model, top_k=3, clarify=CLARIFY_THRESHOLD):
        self.m, self.top_k, self.clarify = model, top_k, clarify
    def ask(self, query):
        query = (query or "").strip()
        if not query:
            return {"query": query, "intent": None, "confidence": 0.0, "status": "empty",
                    "answer": "Please type a question about campus services.", "top": []}
        P = self.m.proba([query])[0]; order = P.argsort()[::-1]
        top = [(self.m.labels[i], float(P[i])) for i in order[: self.top_k]]
        intent, conf = top[0]
        if conf < self.clarify:
            names = ", ".join(t[0].replace("_", " ") for t in top if t[0] != OOS)
            return {"query": query, "intent": None, "confidence": conf, "status": "clarify", "top": top,
                    "answer": "I am not sure I understood. Could you rephrase? Did you mean one of: " + names + "?"}
        return {"query": query, "intent": intent, "confidence": conf,
                "status": "out_of_scope" if intent == OOS else "answered", "answer": ANSWERS[intent], "top": top}

def build_bot(path="results/campusbot.pkl", retrain=False):
    import os, pickle
    from data import TRAIN
    if os.path.exists(path) and not retrain:
        return CampusBot(pickle.load(open(path, "rb")))
    X = [t for ts in TRAIN.values() for t in ts]; y = [l for l, ts in TRAIN.items() for t in ts]
    m = Hybrid(alpha=1.0, tau=0.0).fit(X, y); os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(m, open(path, "wb")); return CampusBot(m)
