"""A small tool: give it a passage and it says who wrote it, and which words decided.

Run:  python predict.py "Paste a passage of English text here ..."
  or: python predict.py < passage.txt
Needs train.csv in the same folder.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

train = pd.read_csv("train.csv")
vec = CountVectorizer()
model = MultinomialNB().fit(vec.fit_transform(train.text), train.author)

text = " ".join(sys.argv[1:]).strip() or sys.stdin.read().strip()
X = vec.transform([text])
if X.sum() == 0:
    sys.exit("No known words in this text. Please paste a longer English passage.")

proba = model.predict_proba(X)[0]
k = int(proba.argmax())
print("Prediction:", model.classes_[k], "(probability %.2f)" % proba[k])

words = np.array(vec.get_feature_names_out())
diff = model.feature_log_prob_[k] - model.feature_log_prob_[1 - k]  # how much a word favours the prediction
score = X.toarray()[0] * diff
top = np.argsort(-score)[:8]
print("Words that pushed towards", model.classes_[k] + ":")
for j in top:
    if score[j] > 0:
        print("  %-12s used %d time(s), score %.1f" % (words[j], X.toarray()[0][j], score[j]))
