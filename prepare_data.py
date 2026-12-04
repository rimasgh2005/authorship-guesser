"""Step 1: build train.csv and test.csv from two books of the NLTK Gutenberg corpus.

Run:  python prepare_data.py
"""
import csv
import random
import re

import nltk

nltk.download("gutenberg")
from nltk.corpus import gutenberg  # noqa: E402

SEED = 42
PASSAGE_WORDS = 100
BOOKS = {"Austen": "austen-emma.txt", "Melville": "melville-moby_dick.txt"}


def clean(text):
    # remove the title line such as [Emma by Jane Austen 1816], so the author name is not a clue
    text = re.sub(r"^\s*\[.*?\]", "", text, count=1, flags=re.S)
    return " ".join(text.split())


def to_passages(text, n=PASSAGE_WORDS):
    words = text.split()
    return [" ".join(words[i:i + n]) for i in range(0, len(words) - n + 1, n)]


passages = {}
for author, fileid in BOOKS.items():
    text = clean(gutenberg.raw(fileid))
    passages[author] = to_passages(text)
    print(author, "-", len(text.split()), "words ->", len(passages[author]), "passages")

rng = random.Random(SEED)
n = min(len(p) for p in passages.values())  # same number of passages per author
train, test = [], []
for author, plist in passages.items():
    plist = rng.sample(plist, n)
    cut = int(n * 0.8)
    train += [(p, author) for p in plist[:cut]]
    test += [(p, author) for p in plist[cut:]]
rng.shuffle(train)
rng.shuffle(test)

for name, rows in (("train", train), ("test", test)):
    with open(name + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "author"])
        w.writerows(rows)

print("per author:", n, "| train:", len(train), "| test:", len(test))
