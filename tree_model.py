# Gradient-boosted trees on the same splits as the MLP, as a comparison.
# Settings are chosen on dev only. Test is scored once, for the chosen model.
from itertools import product

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score


def load_split(name):
    df = pd.read_csv(f'data/clean/clean_{name}.csv')
    return df.drop(columns=['health_condition', 'id']), df['health_condition']


if __name__ == "__main__":
    Xtr, Ytr = load_split('train')
    Xdev, Ydev = load_split('dev')

    best_dev, best_model, best_params = -1, None, None
    for lr, leaves, l2 in product([0.05, 0.1], [15, 31, 63], [0.0, 1.0]):
        params = {'learning_rate': lr, 'max_leaf_nodes': leaves, 'l2_regularization': l2}
        # class_weight='balanced' weights classes by 1/count, like the MLP's loss.
        # early stopping uses 10% of train, so dev is only used to compare settings
        model = HistGradientBoostingClassifier(
            max_iter=500, early_stopping=True, class_weight='balanced', random_state=42, **params)
        model.fit(Xtr, Ytr)
        dev = balanced_accuracy_score(Ydev, model.predict(Xdev))
        print(f"{params} trees = {model.n_iter_}, dev bal_accuracy: {dev:.6f}", flush=True)
        if dev > best_dev:
            best_dev, best_model, best_params = dev, model, params

    print(f"\nBest on dev: {best_params}")
    print(f"train bal_accuracy: {balanced_accuracy_score(Ytr, best_model.predict(Xtr)):.6f}")
    print(f"dev bal_accuracy:   {best_dev:.6f}")
    Xte, Yte = load_split('test')
    print(f"test bal_accuracy:  {balanced_accuracy_score(Yte, best_model.predict(Xte)):.6f}")
