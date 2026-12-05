# Who Wrote This? An Authorship Guesser for Two Authors

CS1763 Natural Language Processing, Al-Baha University (project by Yara Sultan Alghamdi and Remas Saleh).

The tool reads a short English passage and decides who wrote it: **Jane Austen** (*Emma*) or **Herman Melville** (*Moby Dick*). It compares a majority-class baseline with a bag-of-words **Naive Bayes** classifier and runs four small experiments (stop words removed, names masked, chapter headings removed, 25-word passages).

Note: the model separates two *books* (their topics and character names) at least as much as two *authors*; see the limits in the report.

## Data

- Source: the NLTK copy of the Project Gutenberg corpus (`austen-emma.txt`, `melville-moby_dick.txt`).
- Terms of use: Project Gutenberg License; the books are public domain.
- Download date: 3-12-2026 (the Project Gutenberg website was down for maintenance, so we used the copy that comes with NLTK).
- Passages: 100 words each; 1,581 per author; one split with seed 42 into train (2,528) and test (634). The split is saved in `train.csv` and `test.csv`.
- Data check (printed by `experiments.py`): no missing labels, no duplicate passages, no passage shared by train and test.

## How to run

```
pip install -r requirements.txt
python prepare_data.py     # creates train.csv and test.csv (needs internet for the NLTK download)
python experiments.py      # data check, baseline and all experiments
python predict.py "Paste a short English passage here ..."   # the small tool
```

`train.csv` and `test.csv` are already in this repository, so you can skip `prepare_data.py` and run `experiments.py` and `predict.py` directly.

## Files

- `prepare_data.py`: builds `train.csv` and `test.csv`.
- `experiments.py`: runs everything and writes the output files below.
- `predict.py`: prints the predicted author of a passage and the words that decided.
- `results_table.csv`: accuracy, macro-F1, errors and the paired comparison with plain Naive Bayes for every setting.
- `per_author_25w.csv`: precision, recall and F1 per author for the 25-word run.
- `errors_25w.csv`: the errors of the 25-word run, shuffled with seed 42 (rows 0-9 studied by Yara, rows 10-19 by Remas).
- `examples_correct.csv`: four correct predictions from the test set.
- `top_words.png`: the 15 most informative words for each author.

## Results (test set)

| Setting | Passage length | Test passages | Accuracy | Errors |
|---|---|---|---|---|
| Baseline (always Austen) | 100 | 634 | 0.500 | 317 |
| Naive Bayes | 100 | 634 | 0.997 | 2 |
| NB, stop words removed | 100 | 634 | 0.998 | 1 |
| NB, names masked | 100 | 634 | 0.995 | 3 |
| NB, chapter headings removed | 100 | 634 | 0.997 | 2 |
| Naive Bayes | 25 | 2,536 | 0.974 | 65 |
| NB, stop words removed | 25 | 2,536 | 0.977 | 59 |
| NB, names masked | 25 | 2,536 | 0.962 | 96 |
| NB, chapter headings removed | 25 | 2,536 | 0.974 | 65 |

## Notes

- Every setting was run once on the test set; nothing was tuned on it. The 25-word experiment was added after we saw that the 100-word run had only 2 errors.
- Earlier exploratory notebooks and files were removed from this repository (they used a different 200-word split); all numbers in the report come from `experiments.py`.
- The full report (method, results, error analysis) is in the submitted report.
- AI use: we used Claude (Anthropic); see Section 8 of the report.
