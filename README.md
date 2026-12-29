# Playground Series S6E7 — Student Health Classification

This project is my first attempt at tackling a Kaggle competition, specifically their Playground Series. Check out my performance here: https://www.kaggle.com/competitions/playground-series-s6e7

## Overview

The competition was a classification challenge, using 15 numerical and categorical features to classify students as "at-risk," "unhealthy," or "fit."

The typical architecture of choice for tabular data like this is random forests and similar tree-based models. Since I had just learned how to implement an MLP, though, I decided to try that instead. It was a good chance to expand my capabilities across a larger segment of the ML pipeline: I preprocessed the data using pandas, built the model (Linear, BatchNorm, Tanh), and fine-tuned it using Optuna TPE.

## Setup

Tested with Python 3.9. Run everything from the repo root.

1. Install the packages:

   ```bash
   python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
   ```

2. Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/playground-series-s6e7) into `data/raw/`.

3. Split and clean the data into `data/clean/`:

   ```bash
   python preprocessing.py
   ```

| File | What it does |
|---|---|
| `train_best_mlp.py` | Trains one MLP with the best dev settings in `runs.csv` |
| `tree_model.py` | Tunes and scores a tree model on the same splits |
| `hpo.py` | The full Optuna search (100 models, slow). Adds a row to `runs.csv` per model |
| `final.ipynb` | Trains the submitted model and writes the Kaggle submission |

## What I Learned

A couple things I learned along the way: what `bal_accuracy_score` actually measures, and how different choices of loss and reward function can affect the way a model trains. Implementing most of the data processing steps by hand (see `preprocessing.py`) also gave me a much better feel for the nuances of data cleaning; there were plenty of decisions I could have made differently that would have shifted what my model saw before training even started.

## Results

I achieved a `bal_accuracy_score` of 0.9468, with an honest ceiling around 0.9509. My leaderboard position and these scores will update once the competition closes and the larger dataset is reintroduced.

## Next Steps

For future models, I'd like to deepen my understanding of Bayesian optimization, ideally by working through it manually or at least breaking apart its core components. That should let me approach it with a better sense of its strengths and weaknesses. Having real depth in my other steps, especially building and diagnosing the model itself (manual backprop, broadcasting), made those parts noticeably easier, and I want that same depth here too.

MLPs turned out to be genuinely interesting to work with. I hope to apply more of them in the future.
