# Real-Time Adaptive Intrusion Detection System Using Federated Deep Learning in Computer Networks

A Federated Deep Learning-based Intrusion Detection System (FDL-IDS). Multiple client nodes train a shared **CNN-BiLSTM** model on the **NSL-KDD** dataset with **Flower (flwr)** without sharing raw traffic data. A **Flask-SocketIO** dashboard simulates attacks and shows real-time detection.

Project funded by KSCST (Ref. No. 49s_BE_5794).

## Features

- **5-class traffic classification:** Normal, DoS, Probe, R2L, U2R
- **Federated training** with Flower: FedAvg, FedProx, FedMedian
- **CNN-BiLSTM** model built in PyTorch
- **Live dashboard** with separate pages for two clients (Alice, Bob) and an attacker
- **Targeted attack injection:** DoS, Probe, R2L, U2R on Alice, Bob, or both, with visual effects
- **File scanner** using executable headers, suspicious strings, entropy and double-extension checks

## Project Structure

```
fdl_ids/
├── fl/
│   ├── data.py        # NSL-KDD loading, preprocessing, client partitioning
│   ├── model.py       # CNN-BiLSTM
│   ├── client.py      # Flower client
│   └── server.py      # Flower server and strategies
├── dashboard/
│   ├── app.py         # Flask-SocketIO app
│   ├── scanner.py     # File scanner
│   ├── templates/
│   └── static/
├── data/              # Put NSL-KDD files here
├── models/            # Saved global model (global.pt)
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/VishruthDeshpande/Real-Time-Adaptive-Intrusion-Detection-System-Using-Federated-Deep-Learning-in-Computer-Networks.git
cd Real-Time-Adaptive-Intrusion-Detection-System-Using-Federated-Deep-Learning-in-Computer-Networks
pip install -r requirements.txt
```

Download the NSL-KDD dataset and place `KDDTrain+.txt` (and optionally `KDDTest+.txt`) in the `data/` folder. If the files are missing, synthetic demo data is used instead, so results are not meaningful.

## Run Federated Training

Use three terminals:

```bash
# Terminal 1: server
python -m fl.server --strategy fedavg --rounds 10 --n-clients 2

# Terminal 2: Alice
python -m fl.client --cid 0

# Terminal 3: Bob
python -m fl.client --cid 1
```

Options: `--strategy fedavg|fedprox|fedmedian`, `--rounds N`, `--epochs N`, `--mu` (FedProx).

To run clients on other machines, point them at the server:
`python -m fl.client --cid 1 --server <server-ip>:8080`

After training, the global model is saved to `models/global.pt`.

## Run the Dashboard

```bash
python -m dashboard.app
```

Open `http://localhost:5000` (set `PORT=xxxx` to change the port).

| Page | Purpose |
|------|---------|
| `/client/alice`, `/client/bob` | Client nodes: live alerts and file scanner |
| `/attacker` | Choose a target and launch DoS / Probe / R2L / U2R |

The dashboard uses `models/global.pt` if it exists; otherwise it falls back to a simple nearest-centroid detector. The pages load socket.io from a CDN, so the browser needs internet access.

## Tech Stack

Python, PyTorch, Flower, Flask, Flask-SocketIO, NumPy, pandas

## Team

Vishruth Deshpande, Aban Ulla Khan, Kareem Khan, Mohammed Khais

Faculty guide: Prof. Manoj D.R., Sri Siddhartha Institute of Technology (SSIT), Tumakuru
