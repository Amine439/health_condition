# Trains one MLP with the settings of the best dev run in runs.csv
import pandas as pd
from model import RUNS_CSV, Training, load_splits

if __name__ == "__main__":
    runs = pd.read_csv(RUNS_CSV)
    best = runs.loc[runs['dev_bal_accuracy'].idxmax()]  # chosen on dev only
    hparams = {k: int(best[k]) for k in ['n_layers', 'n_hidden', 'batch_size', 'n_epochs', 'seed']}
    print(f"Best dev run is id {int(best['id'])}: {hparams}")

    splits = load_splits('data/clean')
    t = Training(*splits['train'])
    model = t.train(train='train', **hparams)  # also prints the train score

    # split_loss only prints, so this run is not added to runs.csv
    t.split_loss(*splits['dev'], model, name='dev')
    t.split_loss(*splits['test'], model, name='test')
    print(f"Logged in runs.csv: dev {best['dev_bal_accuracy']:.4f}, test {best['test_bal_accuracy']:.4f}")
