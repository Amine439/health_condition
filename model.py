import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import csv

from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score

# every trained model is logged here (tracked in git, so it lives outside data/)
RUNS_CSV = 'runs.csv'


def load_splits(data_dir):
    splits = {}
    for name in ['train', 'dev', 'test']:
        df = pd.read_csv(f'{data_dir}/clean_{name}.csv')
        splits[name] = (
            torch.tensor(df.drop(columns=['health_condition', 'id']).values.astype('float32'), dtype=torch.float32),
            torch.tensor(df['health_condition'].values,                                        dtype=torch.long)
        )
    return splits

class Training():
    def __init__(self, X, Y):
        self.X, self.Y = X, Y
        class_counts = torch.bincount(self.Y)
        self.weights = 1.0 / class_counts.float()
        self.n_classes = len(class_counts) # health_map = {'fit': 0, 'unhealthy': 1, 'at-risk': 2}

    # test on splits
    @torch.no_grad()
    def split_loss(self, x, y, model, name='split'):
        model.eval()
        logits = model(x)
        preds = logits.argmax(dim=1)
        loss = F.cross_entropy(logits, y, weight=self.weights)
        bal_accuracy = balanced_accuracy_score(y.numpy(), preds.numpy())
        print(name, "loss:", loss.item(), name, "bal_accuracy:", bal_accuracy)
        return name, loss, bal_accuracy
    
    def evaluate_splits(self, model, splits):
        results = dict(model.hparams)
        for name, (x, y) in splits.items():
            _, loss, bal_acc = self.split_loss(x, y, model, name=name)
            results[f'{name}_loss'] = loss.item()
            results[f'{name}_bal_accuracy'] = bal_acc

        with open(RUNS_CSV, 'r') as f:
            next_id = sum(1 for _ in f) - 1  # minus 1 for header row

        results = {'id': next_id, **results}

        # print(list(results.keys()))   

        with open(RUNS_CSV, 'a') as f:
            writer = csv.DictWriter(f, fieldnames=results.keys())
            writer.writerow(results)

        # verify the row actually landed
        with open(RUNS_CSV, 'r') as f:
            last_line = f.readlines()[-1]
        if str(next_id) == last_line.split(',')[0]:
            print(f"id {next_id} confirmed written")
        else:
            print(f"id {next_id} NOT FOUND — last line was: {last_line.strip()}")

        return results


    def train(self, n_layers, n_hidden, batch_size, n_epochs, train, seed):

        n_hidden = n_hidden
        n_features = self.X.shape[1] # 38
        n_examples = self.X.shape[0] # 690,088
        batch_size = batch_size
        n_epochs = n_epochs

        model = MLP(n_features, n_layers, n_hidden, self.n_classes, seed)
        model.hparams.update({'batch_size': batch_size, 'n_epochs': n_epochs})
        model.train()
        parameters = list(model.parameters())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # LR DECAY LATER!!!

        print(f'n_layers = {n_layers}, n_hidden = {n_hidden}, batch_size = {batch_size}, n_epochs = {n_epochs}, n_parameters = {sum(p.numel() for p in parameters)}')

        for epoch in range(n_epochs):
            perm = torch.randperm(n_examples)
            print(f'     Epoch {epoch + 1}')
            for i in range(0, n_examples, batch_size):
                idx = perm[i:i+batch_size]
                Xb, Yb = self.X[idx], self.Y[idx]
                logits = model(Xb)
                loss = F.cross_entropy(logits, Yb, weight=self.weights)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            print(f'{i:7d}/{n_examples}: {loss.item():.4f}')
                    

        
        self.split_loss(self.X, self.Y, model, train)
        return model



# model
class MLP(torch.nn.Module):
    def __init__(self, n_features, n_layers, n_hidden, n_classes, seed):
        torch.manual_seed(seed)
        super().__init__()
        self.hparams = {
            'n_features': n_features, 'n_layers': n_layers,
            'n_hidden': n_hidden, 'n_classes': n_classes, 'seed': seed
        }

        layers = [torch.nn.Linear(n_features, n_hidden), torch.nn.BatchNorm1d(n_hidden), torch.nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [torch.nn.Linear(n_hidden, n_hidden), torch.nn.BatchNorm1d(n_hidden), torch.nn.Tanh()]
        layers.append(torch.nn.Linear(n_hidden, n_classes))

        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    



# diagnosing
# ud_history = []  # <-- ADDED: one entry per step
# if epoch == 2:  # <-- ADDED: epoch index 2 = the 3rd epoch (0-indexed)
#     optimizer.param_groups[0]['lr'] = 0.001
                # lr = optimizer.param_groups[0]['lr']  # <-- ADD THIS: read live lr each step
                    # ADDED: capture update:data ratio before weights change
                    # ud = []
                    # with torch.no_grad():
                    #     for name, p in model.named_parameters():
                    #         if p.grad is None or 'weight' not in name or 'net.' not in name:
                    #             continue
                    #         if isinstance(dict(model.named_modules())[name.rsplit('.', 1)[0]], torch.nn.Linear):
                    #             update = lr * p.grad
                    #             ratio = (update.std() / p.data.std()).log10().item()
                    #             ud.append((name, ratio))
                    # ud_history.append(ud)