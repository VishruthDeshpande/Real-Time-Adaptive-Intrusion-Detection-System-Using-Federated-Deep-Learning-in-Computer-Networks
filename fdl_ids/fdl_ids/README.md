# FDL-IDS — Federated Deep Learning Intrusion Detection

CNN-BiLSTM on NSL-KDD (5 classes: Normal, DoS, Probe, R2L, U2R), trained with Flower; Flask-SocketIO dashboard.

## Setup
    pip install -r requirements.txt
Put `KDDTrain+.txt` (and optionally `KDDTest+.txt`) in `data/`. Without them, synthetic demo data is used.

## Train (3 terminals)
    python -m fl.server --strategy fedavg --rounds 10 --n-clients 2     # or fedprox / fedmedian
    python -m fl.client --cid 0        # Alice
    python -m fl.client --cid 1 --server <server-ip>:8080    # Bob (other machine: use the server's IP / Tailscale IP)
The final global model is saved to `models/global.pt`.

## Dashboard
    python -m dashboard.app            # http://localhost:5000  (PORT=xxxx to change)
Pages: `/client/alice`, `/client/bob`, `/attacker`. Attacker picks Alice, Bob, or Both and fires DoS/Probe/R2L/U2R;
only the targeted client(s) show the alert and visual effect. Each client page has a file scanner.
The dashboard uses `models/global.pt` if present, otherwise a nearest-centroid fallback.
(The page loads socket.io from cdnjs, so the browser needs internet.)

## Scanner
Score-based: executable header, suspicious strings, high entropy on non-compressed data, double extension.
File extension alone never flags a file.
