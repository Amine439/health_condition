import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "data/raw")
CLEAN_DIR = os.path.join(BASE, "data/clean")


class Preprocessing:
    def __init__(self):
        pass

    def stratify(self, df):

        self.df_train, df_temp = train_test_split(
        df, test_size=0.10,
        stratify=df['health_condition'], random_state=42
        )

        self.df_dev, self.df_test = train_test_split(
        df_temp, test_size=0.50,
        stratify=df_temp['health_condition'], random_state=42
        )



    def clean(self, df, train=False, real=False):

        if not real:
            # pull out id and health_condition
            saved_cols = df[['id', 'health_condition']].copy()
            df = df.drop(columns=['id', 'health_condition'])
            # map health_condition to indices for cross_entropy
            health_map = {'fit': 0, 'unhealthy': 1, 'at-risk': 2}
            saved_cols['health_condition'] = saved_cols['health_condition'].map(health_map)
        else:
            # pull out id only
            saved_cols = df[['id']].copy()
            df = df.drop(columns=['id'])

        num_cols = df.select_dtypes(include=['int64', 'float64', 'int32']).columns

        if train: 
            
            # 1.1 fish out median from training data
            self.median = df[num_cols].median()

            # 1.2 median fill training data
            for col in num_cols:
                if df[col].isna().any():
                    df[col + '_was_missing'] = df[col].isna().astype(int)
                    df[col] = df[col].fillna(self.median[col])

            # 1.3 fish out mean/std from training data
            self.mean = df[num_cols].mean()
            self.std = df[num_cols].std()

            # 1.4 normalize training data

        else:
            # 2.1 median fill
            for col in num_cols:
                if df[col].isna().any():
                    df[col + '_was_missing'] = df[col].isna().astype(int)
                    df[col] = df[col].fillna(self.median[col])

        # normalize data
        for col in num_cols:
            df[col] = (df[col] - self.mean[col]) / self.std[col]

        
        # one_hot encode
        df = pd.get_dummies(df, dummy_na=True)

        if train:
            self.columns = df.columns
        else:
            df = df.reindex(columns=self.columns, fill_value=0)

        if not real:
            df = pd.concat([df, saved_cols], axis=1)
            print(f"health_condition unique values: {df['health_condition'].unique()}")
        else:
            df = pd.concat([df, saved_cols], axis=1)



        # BIG CHECK
        checks = {
            "no NaNs": df.isna().sum().sum() == 0,
            "no infinite values": np.isinf(df.select_dtypes(include=['float32', 'float64'])).sum().sum() == 0,
            "no object dtypes left": (df.dtypes == 'object').sum() == 0,
        }

        if all(checks.values()):
            print("All checks have been completed.")
        else:
            failed = [name for name, passed in checks.items() if not passed]
            print(f"There is a mistake in the checks: {failed}")

        print(f"Shape: {df.shape}")

        return df


def save_csv(df, path, label):
    try:
        df.to_csv(path, index=False)
    except Exception as e:
        print(f"Upload failed ({label}): {e}")
    else:
        print(f"{label} has been cleaned and uploaded")


def main():
    """Read data/raw, split and clean it, and write the results to data/clean."""
    os.makedirs(CLEAN_DIR, exist_ok=True)

    p = Preprocessing()
    p.stratify(pd.read_csv(os.path.join(RAW_DIR, "train.csv")))

    # train must be cleaned first: dev, test and Kaggle data reuse its median, mean and std
    save_csv(p.clean(p.df_train, train=True), os.path.join(CLEAN_DIR, "clean_train.csv"), "Train data")
    save_csv(p.clean(p.df_dev), os.path.join(CLEAN_DIR, "clean_dev.csv"), "Dev data")
    save_csv(p.clean(p.df_test), os.path.join(CLEAN_DIR, "clean_test.csv"), "Test data")

    # Kaggle's unlabelled test set is only needed for a submission (final.ipynb)
    kaggle_path = os.path.join(RAW_DIR, "test.csv")
    if os.path.exists(kaggle_path):
        save_csv(p.clean(pd.read_csv(kaggle_path), real=True),
                 os.path.join(CLEAN_DIR, "clean_kaggle_test.csv"), "Kaggle data")
    else:
        print("data/raw/test.csv not found, skipping Kaggle data")


if __name__ == "__main__":
    main()
