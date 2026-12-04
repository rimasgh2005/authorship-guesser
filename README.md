# Who Wrote This? An Authorship Guesser for Two Authors

CS1763 Natural Language Processing, Al-Baha University (project by Yara Sultan Alghamdi and Remas Saleh).

The tool reads a short English passage and decides who wrote it: **Jane Austen** (*Emma*) or **Herman Melville** (*Moby Dick*). It compares a majority-class baseline with a bag-of-words **Naive Bayes** classifier and runs three small experiments (stop words removed, names masked, 25-word passages).

## Data

- Source: the NLTK copy of the Project Gutenberg corpus (`austen-emma.txt`, `melville-moby_dick.txt`).
- Terms of use: Project Gutenberg License; the books are public domain.
- Download date: 2-12-2026 (the Project Gutenberg website was down for maintenance that day, so we used the copy that comes with NLTK).
- Passages: 100 words each; 1,581 per author; one split with seed 42 into train (2,528) and test (634). The split is saved in `train.csv` and `test.csv`.

## How to run

```
pip install nltk scikit-learn pandas matplotlib
python prepare_data.py     # creates train.csv and test.csv (needs internet for the NLTK download)
python experiments.py      # runs the baseline and all experiments
```

If you only want to repeat the experiments, `train.csv` and `test.csv` are already in this repository, so you can run just `python experiments.py`.

## Outputs of `experiments.py`

- `results_table.csv`: accuracy, macro-F1 and number of errors for every setting.
- `errors_25w.csv`: the errors of the 25-word run, shuffled with seed 42 (rows 0-9 studied by Yara, rows 10-19 by Remas).
- `top_words.png`: the 15 most informative words for each author.
- low_confidence.csv: Contains the predictions where the model's confidence score was low, used for manual error analysis.

## Results (test set)

| Setting | Passage length | Test passages | Accuracy | Errors |
|---|---|---|---|---|
| Baseline (always Austen) | 100 | 634 | 0.500 | 317 |
| Naive Bayes | 100 | 634 | 0.997 | 2 |
| NB, stop words removed | 100 | 634 | 0.998 | 1 |
| NB, names masked | 100 | 634 | 0.997 | 2 |
| Naive Bayes | 25 | 2,536 | 0.974 | 65 |
| NB, stop words removed | 25 | 2,536 | 0.977 | 59 |
| NB, names masked | 25 | 2,536 | 0.962 | 97 |

## Notes

- Every setting was run once on the test set; nothing was tuned on it.
- The full report (method, results, error analysis) is in the submitted report.
- AI use: we used Claude (Anthropic); see Section 8 of the report.
