"""Flower server.  python -m fl.server --strategy fedavg --rounds 10 --n-clients 2"""
import argparse
import os
from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn

from .data import load_dataset
from .model import CNNBiLSTM

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "global.pt")


def weighted_avg(metrics):
    total = sum(n for n, _ in metrics)
    return {"accuracy": sum(n * m["accuracy"] for n, m in metrics) / max(total, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fedavg", "fedprox", "fedmedian"], default="fedavg")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--n-clients", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--mu", type=float, default=0.1, help="FedProx proximal term")
    ap.add_argument("--address", default="0.0.0.0:8080")
    a = ap.parse_args()

    _, _, Xte, yte = load_dataset()
    Xte, yte = torch.from_numpy(Xte), torch.from_numpy(yte)
    model, latest = CNNBiLSTM(), {}

    def evaluate_fn(server_round, parameters, config):
        keys = model.state_dict().keys()
        model.load_state_dict(OrderedDict((k, torch.tensor(v)) for k, v in zip(keys, parameters)), strict=True)
        latest["sd"] = {k: v.clone() for k, v in model.state_dict().items()}
        model.eval()
        with torch.no_grad():
            out = model(Xte)
            loss = nn.functional.cross_entropy(out, yte).item()
            acc = (out.argmax(1) == yte).float().mean().item()
        print(f"[server] round {server_round}: global loss={loss:.4f} acc={acc:.4f}")
        return loss, {"accuracy": acc}

    def fit_config(rnd):
        return {"epochs": a.epochs, "proximal_mu": a.mu if a.strategy == "fedprox" else 0.0}

    common = dict(fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=a.n_clients,
                  min_evaluate_clients=a.n_clients, min_available_clients=a.n_clients,
                  evaluate_fn=evaluate_fn, on_fit_config_fn=fit_config,
                  evaluate_metrics_aggregation_fn=weighted_avg)
    if a.strategy == "fedprox":
        strategy = fl.server.strategy.FedProx(proximal_mu=a.mu, **common)
    elif a.strategy == "fedmedian":
        strategy = fl.server.strategy.FedMedian(**common)
    else:
        strategy = fl.server.strategy.FedAvg(**common)

    fl.server.start_server(server_address=a.address,
                           config=fl.server.ServerConfig(num_rounds=a.rounds), strategy=strategy)
    if "sd" in latest:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        torch.save(latest["sd"], MODEL_PATH)
        print(f"[server] saved global model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
