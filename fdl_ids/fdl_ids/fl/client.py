"""Flower client. One per node:  python -m fl.client --cid 0 (Alice)  /  --cid 1 (Bob)."""
import argparse
from collections import OrderedDict

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data import load_dataset, partition
from .model import CNNBiLSTM

NAMES = ["Alice", "Bob"]


class IDSClient(fl.client.NumPyClient):
    def __init__(self, cid, n_clients):
        self.name = NAMES[cid] if cid < len(NAMES) else f"client{cid}"
        Xtr, ytr, Xte, yte = load_dataset()
        Xtr, ytr = partition(Xtr, ytr, cid, n_clients)
        Xte, yte = partition(Xte, yte, cid, n_clients)
        mk = lambda X, y, sh: DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                                         batch_size=128, shuffle=sh)
        self.train_dl, self.test_dl = mk(Xtr, ytr, True), mk(Xte, yte, False)
        self.model = CNNBiLSTM()
        print(f"[{self.name}] train={len(Xtr)} test={len(Xte)}")

    def get_parameters(self, config):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, params):
        keys = self.model.state_dict().keys()
        self.model.load_state_dict(
            OrderedDict((k, torch.tensor(np.asarray(v))) for k, v in zip(keys, params)), strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        mu = float(config.get("proximal_mu", 0.0))
        epochs = int(config.get("epochs", 1))
        global_w = [p.detach().clone() for p in self.model.parameters()]
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(epochs):
            for xb, yb in self.train_dl:
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                if mu > 0:  # FedProx proximal term
                    loss = loss + (mu / 2) * sum(
                        ((p - g) ** 2).sum() for p, g in zip(self.model.parameters(), global_w))
                loss.backward()
                opt.step()
        return self.get_parameters({}), len(self.train_dl.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loss_fn = nn.CrossEntropyLoss(reduction="sum")
        total, correct, loss = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in self.test_dl:
                out = self.model(xb)
                loss += loss_fn(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
                total += len(yb)
        return loss / max(total, 1), total, {"accuracy": correct / max(total, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cid", type=int, default=0)
    ap.add_argument("--n-clients", type=int, default=2)
    ap.add_argument("--server", default="127.0.0.1:8080")
    a = ap.parse_args()
    fl.client.start_client(server_address=a.server, client=IDSClient(a.cid, a.n_clients).to_client())
