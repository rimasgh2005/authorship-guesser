"""Step 2: baseline, Naive Bayes, the extra experiments, error file and top-words figure.

Run:  python experiments.py        (needs train.csv and test.csv in the same folder)
Outputs: results_table.csv, errors_25w.csv, top_words.png
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")


def mask_names(t):
    """Remove capitalised words in the middle of a sentence (mostly names)."""
    return re.sub(r"(?<=[a-z,;:] )[A-Z][a-z]+", "", t)


def shorten(df, n):
    """Cut each passage into pieces of n words (each piece stays in its own split)."""
    rows = []
    for t, a in zip(df.text, df.author):
        w = t.split()
        for i in range(0, len(w) - n + 1, n):
            rows.append((" ".join(w[i:i + n]), a))
    return pd.DataFrame(rows, columns=["text", "author"])


def experiment(name, tr, te, prep=None, **kw):
    Xtr, Xte = tr.text, te.text
    if prep:
        Xtr, Xte = Xtr.map(prep), Xte.map(prep)
    vec = CountVectorizer(**kw)
    model = MultinomialNB().fit(vec.fit_transform(Xtr), tr.author)
    pred = model.predict(vec.transform(Xte))
    row = {"experiment": name, "test passages": len(te),
           "accuracy": round(accuracy_score(te.author, pred), 4),
           "macro F1": round(f1_score(te.author, pred, average="macro"), 4),
           "errors": int((pred != te.author).sum())}
    return row, pred, vec, model


rows = []
majority = train.author.value_counts().idxmax()
base_pred = np.array([majority] * len(test))
rows.append({"experiment": "Baseline (always " + majority + ")", "test passages": len(test),
             "accuracy": round(accuracy_score(test.author, base_pred), 4),
             "macro F1": round(f1_score(test.author, base_pred, average="macro"), 4),
             "errors": int((base_pred != test.author).sum())})
print("Baseline per author")
print(classification_report(test.author, base_pred, digits=3, zero_division=0))

r, pred_main, vec_main, model_main = experiment("Naive Bayes, 100 words", train, test)
rows.append(r)
r, _, _, _ = experiment("NB, stop words removed", train, test, stop_words="english")
rows.append(r)
r, _, _, _ = experiment("NB, names masked", train, test, prep=mask_names)
rows.append(r)

tr25, te25 = shorten(train, 25), shorten(test, 25)
r, pred25, _, _ = experiment("NB, short passages (25 words)", tr25, te25)
rows.append(r)
r, _, _, _ = experiment("NB, 25 words, stop words removed", tr25, te25, stop_words="english")
rows.append(r)
r, _, _, _ = experiment("NB, 25 words, names masked", tr25, te25, prep=mask_names)
rows.append(r)

results = pd.DataFrame(rows)
print(results.to_string(index=False))
results.to_csv("results_table.csv", index=False)
print()
print("Naive Bayes (100 words) per author")
print(classification_report(test.author, pred_main, digits=3))

# errors of the 25-word run (shuffled with a fixed seed; rows 0-9 student 1, rows 10-19 student 2)
wrong = te25[pred25 != te25.author].copy()
wrong["predicted"] = pred25[pred25 != te25.author]
wrong = wrong.sample(frac=1, random_state=42).reset_index(drop=True)
wrong.to_csv("errors_25w.csv", index=False)
print("errors in the 25-word run:", len(wrong), wrong.author.value_counts().to_dict())

# top words that give each author away (Naive Bayes, 100 words)
words = np.array(vec_main.get_feature_names_out())
classes = list(model_main.classes_)  # ['Austen', 'Melville']
diff = model_main.feature_log_prob_[0] - model_main.feature_log_prob_[1]  # Austen minus Melville
idx = np.argsort(diff)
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
