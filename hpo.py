# Goal of this scratch is to apply a toy example of a yet-to-be-nammed mental model of optimizer algorithm
import torch
import pandas as pd
from model import Training, load_splits
import random
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
import csv
import optuna
import optuna.visualization as vis
from IPython.display import clear_output

if __name__ == "__main__":
    splits = load_splits('data/clean')
    Xtr, Ytr = splits['train']

    # TPE (Bayes Opt) Optuna Optimizer for hyperparameters

    study = optuna.create_study(direction='maximize')
    t = Training(Xtr, Ytr)

    n_trials = 100
    batch = 5  

    best_value_history = []

    for i in range(n_trials // batch):
        trials = [study.ask() for _ in range(batch)]

        with ProcessPoolExecutor(max_workers=batch) as executor:
            futures = []
            for trial in trials:
                hparams = {
                    'n_layers': trial.suggest_int('n_layers', 10, 22),
                    'n_hidden': trial.suggest_int('n_hidden', 32, 256, step=4),
                    'batch_size': trial.suggest_categorical('batch_size', [256, 512, 1024]),
                    'n_epochs': trial.suggest_int('n_epochs', 10, 20),
                }
                seed = random.randint(0, 2**31 - 1)
                future = executor.submit(t.train, seed=seed, train='train', **hparams)
                futures.append(future)
            models = [f.result() for f in futures]

        for trial, model in zip(trials, models):
            results = t.evaluate_splits(model, splits)
            study.tell(trial, results['dev_bal_accuracy'])

        best_value_history.append(study.best_value)

        # live-updating plot
        clear_output(wait=True)
        plt.figure(figsize=(8, 4))
        plt.plot(best_value_history, marker='o')
        plt.xlabel('Batch (5 trials each)')
        plt.ylabel('Best dev_bal_accuracy so far')
        plt.title(f'Optuna convergence — batch {i+1}/{n_trials // batch}, best so far: {study.best_value:.4f}')
        plt.grid(True, alpha=0.3)
        plt.show()
