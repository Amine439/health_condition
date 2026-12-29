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

Balanced accuracy on my own splits (90% train, 5% dev, 5% test):

| Model | Train | Dev | Test |
|---|---|---|---|
| MLP, best dev run (`runs.csv` id 223: 16 layers, 32 wide, batch 512, 19 epochs) | 0.9476 | 0.9507 | 0.9493 |
| MLP in `final.ipynb` (`runs.csv` id 251: 20 layers, 36 wide, batch 256, 17 epochs) | 0.9473 | 0.9502 | 0.9503 |
| Gradient-boosted trees (`tree_model.py`) | 0.9497 | 0.9522 | 0.9535 |

The tree model scored higher than both MLPs. It was tuned over 12 settings on dev, and only the chosen one was scored on test. Each row is a single trained model on a single split.

`runs.csv` holds 282 logged MLP runs. Two of them (ids 279 and 281) are exact repeats of id 251. Every logged run was scored on test as well as dev, so for the MLPs the test split was not kept fully unseen.

The two scores above cannot be traced to one run. Rounded to four decimals, 0.9468 appears as a train, dev or test score in seven different runs, and 0.9509 appears as the test score of ids 144 and 225. None of these are the model in `final.ipynb`.

**Final Kaggle score:** _TODO (Amine): add public and private score_

## My MLP as a function

_TODO (Amine): write the MLP as a function here_

## Next Steps

For future models, I'd like to deepen my understanding of Bayesian optimization, ideally by working through it manually or at least breaking apart its core components. That should let me approach it with a better sense of its strengths and weaknesses. Having real depth in my other steps, especially building and diagnosing the model itself (manual backprop, broadcasting), made those parts noticeably easier, and I want that same depth here too.

MLPs turned out to be genuinely interesting to work with. I hope to apply more of them in the future.
