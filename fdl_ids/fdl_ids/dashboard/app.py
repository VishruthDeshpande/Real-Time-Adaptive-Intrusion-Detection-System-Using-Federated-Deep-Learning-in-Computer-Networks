"""FDL-IDS dashboard.  python -m dashboard.app   ->  http://localhost:5000
Single server, three pages: /client/alice, /client/bob, /attacker (no per-client ports -> no port collisions)."""
import os
import time

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit, join_room

from fl.data import CLASSES, CENTROIDS, synthetic_samples
from .scanner import scan_bytes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENTS = ("alice", "bob")
ATTACKS = ("DoS", "Probe", "R2L", "U2R")
MAX_UPLOAD = 16 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")


def _load_model():
    path = os.path.join(ROOT, "models", "global.pt")
    try:
        import torch
        from fl.model import CNNBiLSTM
        if not os.path.exists(path):
            return None
        m = CNNBiLSTM()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        return m
    except Exception as e:  # torch missing / bad checkpoint -> fall back gracefully
        print("[dashboard] model not loaded:", e)
        return None


MODEL = _load_model()
MODE = "CNN-BiLSTM (federated global model)" if MODEL else "nearest-centroid fallback (no trained model found)"


def classify(x):
    if MODEL is not None:
        import torch
        with torch.no_grad():
            p = torch.softmax(MODEL(torch.from_numpy(x[None])), dim=1)[0].numpy()
        return int(p.argmax()), float(p.max())
    d = np.linalg.norm(CENTROIDS - x[None], axis=1)
    w = np.exp(-d); w /= w.sum()
    return int(d.argmin()), float(w.max())


@app.route("/")
def index():
    return render_template("index.html", mode=MODE)


@app.route("/client/<name>")
def client_page(name):
    name = name.lower()
    if name not in CLIENTS:
        return "Unknown client", 404
    return render_template("client.html", name=name, title=name.capitalize(), mode=MODE)


@app.route("/attacker")
def attacker_page():
    return render_template("attacker.html", attacks=ATTACKS, clients=CLIENTS, mode=MODE)


@app.route("/scan/<name>", methods=["POST"])
def scan(name):
    name = name.lower()
    f = request.files.get("file")
    if name not in CLIENTS or f is None or not f.filename:
        return jsonify(error="client and file are required"), 400
    result = scan_bytes(f.filename, f.read())
    socketio.emit("scan_event", result, to=name)
    return jsonify(result)


@socketio.on("join")
def on_join(data):
    room = str((data or {}).get("room", "")).lower()
    if room in CLIENTS or room == "attacker":
        join_room(room)
        emit("joined", {"room": room})


@socketio.on("launch_attack")
def on_attack(data):
    data = data or {}
    kind, target = data.get("type"), str(data.get("target", "")).lower()
    if kind not in ATTACKS or (target not in CLIENTS and target != "both"):
        emit("attack_result", {"error": "invalid attack type or target"})
        return
    label = CLASSES.index(kind)
    for t in (CLIENTS if target == "both" else (target,)):
        x, _ = synthetic_samples([label], seed=int(time.time() * 1000) % 2**31)
        idx, conf = classify(x[0])
        ev = {"attack": kind, "target": t, "detected": CLASSES[idx], "confidence": round(conf, 3),
              "correct": idx == label, "mode": MODE, "ts": time.strftime("%H:%M:%S")}
        socketio.emit("attack_event", ev, to=t)
        socketio.emit("attack_result", ev, to="attacker")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="0.0.0.0", port=port, allow_unsafe_werkzeug=True)
