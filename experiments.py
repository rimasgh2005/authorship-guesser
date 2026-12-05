"""Step 2: data check, baseline, Naive Bayes, the extra experiments, errors, examples and figure.

Run:  python experiments.py        (needs train.csv and test.csv in the same folder)
Outputs: results_table.csv, per_author_25w.csv, errors_25w.csv, examples_correct.csv, top_words.png
"""
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# ---------------------------------------------------------------- data check
print("DATA CHECK")
print("missing values:", int(train.isna().sum().sum() + test.isna().sum().sum()))
print("duplicate passages: train", int(train.text.duplicated().sum()), "| test", int(test.text.duplicated().sum()))
print("passages shared by train and test:", len(set(train.text) & set(test.text)))
print("passages per author: train", train.author.value_counts().to_dict(), "| test", test.author.value_counts().to_dict())
print()

# ---------------------------------------------------------------- helpers
HEADING = re.compile(r"\b(?:CHAPTER|VOLUME)\b(?:\s+(?:[IVXLC]+|\d+)\b\.?)?")


def drop_headings(t):
    """Remove headings such as 'CHAPTER XIV' or 'CHAPTER 75'."""
    return HEADING.sub("", t)


def make_name_masker(train_texts, min_count=3, min_cap=0.9):
    """Find words that are almost always written with a capital letter in the TRAINING text
    (names, titles such as Mr/Mrs/Miss, places) and return a function that removes them."""
    total, capital = Counter(), Counter()
    for t in train_texts:
        for tok in re.findall(r"[A-Za-z]+", t):
            k = tok.lower()
            total[k] += 1
            capital[k] += tok[0].isupper()
    names = {k for k, n in total.items() if n >= min_count and len(k) > 1 and capital[k] / n >= min_cap}

    def mask(t):
        return re.sub(r"[A-Za-z]+",
                      lambda m: "" if (m.group(0)[0].isupper() and m.group(0).lower() in names) else m.group(0), t)
    return mask


def shorten(df, n):
    """Cut each passage into pieces of n words (each piece stays in its own split)."""
    rows = []
    for t, a in zip(df.text, df.author):
        w = t.split()
        for i in range(0, len(w) - n + 1, n):
            rows.append((" ".join(w[i:i + n]), a))
    return pd.DataFrame(rows, columns=["text", "author"])


def experiment(name, tr, te, prep=None, make_prep=None, ref_pred=None, **kw):
    Xtr, Xte = tr.text, te.text
    if make_prep:
        prep = make_prep(tr.text)
    if prep:
        Xtr, Xte = Xtr.map(prep), Xte.map(prep)
    vec = CountVectorizer(**kw)
    model = MultinomialNB().fit(vec.fit_transform(Xtr), tr.author)
    pred = model.predict(vec.transform(Xte))
    y = te.author.values
    row = {"experiment": name, "test passages": len(te),
           "accuracy": round(accuracy_score(y, pred), 4),
           "macro F1": round(f1_score(y, pred, average="macro"), 4),
           "errors": int((pred != y).sum()), "fixed": "", "broken": "", "p value": ""}
    if ref_pred is not None:  # paired comparison with plain Naive Bayes (exact McNemar test)
        fixed = int(((ref_pred != y) & (pred == y)).sum())
        broken = int(((ref_pred == y) & (pred != y)).sum())
        row["fixed"], row["broken"] = fixed, broken
        pv = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
        row["p value"] = "<0.001" if pv < 0.001 else round(pv, 3)
    return row, pred, vec, model


# ---------------------------------------------------------------- 100-word passages
rows = []
majority = train.author.value_counts().idxmax()
base_pred = np.array([majority] * len(test))
rows.append({"experiment": "Baseline (always " + majority + ")", "test passages": len(test),
             "accuracy": round(accuracy_score(test.author, base_pred), 4),
             "macro F1": round(f1_score(test.author, base_pred, average="macro"), 4),
             "errors": int((base_pred != test.author).sum()), "fixed": "", "broken": "", "p value": ""})
print("Baseline per author")
print(classification_report(test.author, base_pred, digits=3, zero_division=0))

r, pred_main, vec_main, model_main = experiment("Naive Bayes, 100 words", train, test)
rows.append(r)
for name, kw in (("NB, stop words removed", dict(stop_words="english")),
                 ("NB, names masked", dict(make_prep=make_name_masker)),
                 ("NB, chapter headings removed", dict(prep=drop_headings))):
    r, _, _, _ = experiment(name, train, test, ref_pred=pred_main, **kw)
    rows.append(r)

# ---------------------------------------------------------------- 25-word pieces
tr25, te25 = shorten(train, 25), shorten(test, 25)
r, pred25, _, _ = experiment("NB, short passages (25 words)", tr25, te25)
rows.append(r)
for name, kw in (("NB, 25 words, stop words removed", dict(stop_words="english")),
                 ("NB, 25 words, names masked", dict(make_prep=make_name_masker)),
                 ("NB, 25 words, chapter headings removed", dict(prep=drop_headings))):
    r, _, _, _ = experiment(name, tr25, te25, ref_pred=pred25, **kw)
    rows.append(r)

results = pd.DataFrame(rows)
print(results.to_string(index=False))
results.to_csv("results_table.csv", index=False)
print()
print("Naive Bayes (100 words) per author")
print(classification_report(test.author, pred_main, digits=3))
print("Naive Bayes (25 words) per author")
print(classification_report(te25.author, pred25, digits=3))
pd.DataFrame(classification_report(te25.author, pred25, digits=3, output_dict=True)).T.to_csv("per_author_25w.csv")

# ---------------------------------------------------------------- errors and examples
wrong = te25[pred25 != te25.author].copy()
wrong["predicted"] = pred25[pred25 != te25.author]
wrong = wrong.sample(frac=1, random_state=42).reset_index(drop=True)
wrong.to_csv("errors_25w.csv", index=False)
print("errors in the 25-word run:", len(wrong), wrong.author.value_counts().to_dict())

proba = model_main.predict_proba(vec_main.transform(test.text)).max(axis=1)
ok = test[pred_main == test.author].copy()
ok["predicted"] = pred_main[pred_main == test.author]
ok["probability"] = proba[pred_main == test.author].round(3)
examples = ok.groupby("author", group_keys=False).sample(2, random_state=42)
examples.to_csv("examples_correct.csv", index=False)

# ---------------------------------------------------------------- top words (Naive Bayes, 100 words)
words = np.array(vec_main.get_feature_names_out())
classes = list(model_main.classes_)
assert classes == ["Austen", "Melville"]  # class 0 is Austen, class 1 is Melville
diff = model_main.feature_log_prob_[0] - model_main.feature_log_prob_[1]  # Austen minus Melville
idx = np.argsort(diff, kind="stable")  # stable: ties are broken alphabetically
mel, aus = idx[:15], idx[-15:]
print("Melville:", list(words[mel]))
print("Austen:", list(words[aus][::-1]))
sel = list(mel) + list(aus)
plt.figure(figsize=(7, 7))
plt.barh(words[sel], diff[sel], color=["#b03a2e"] * 15 + ["#2e6db0"] * 15)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("log P(word | Austen) - log P(word | Melville)")
plt.title("Top 15 words per author (blue = Austen, red = Melville)")
plt.tight_layout()
plt.savefig("top_words.png", dpi=200)
