"""NSL-KDD loading, preprocessing, partitioning. Falls back to synthetic data if the dataset is absent."""
import os
import zlib
import numpy as np

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
N_FEATURES = 41
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

_ATTACKS = {
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
           "snmpguess snmpgetattack httptunnel sendmail named",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps",
}
LABEL_MAP = {"normal": 0}
for _i, _c in enumerate(CLASSES[1:], start=1):
    for _a in _ATTACKS[_c].split():
        LABEL_MAP[_a] = _i

# Class centroids for synthetic data (also reused by the dashboard simulator).
CENTROIDS = np.random.default_rng(123).random((len(CLASSES), N_FEATURES)).astype(np.float32)


def synthetic_samples(labels, seed=None):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    x = CENTROIDS[labels] + rng.normal(0, 0.2, (len(labels), N_FEATURES))
    return np.clip(x, 0, 1).astype(np.float32), labels


def _synthetic(n=20000, seed=7):
    rng = np.random.default_rng(seed)
    y = rng.choice(len(CLASSES), size=n, p=[0.5, 0.25, 0.12, 0.10, 0.03])
    return synthetic_samples(y, seed=seed + 1)


def _read_nsl(path):
    import pandas as pd
    df = pd.read_csv(path, header=None)
    y = df.iloc[:, 41].astype(str).str.strip().str.lower().map(LABEL_MAP)
    keep = y.notna().to_numpy()
    X = df.iloc[:, :41].copy()
    for c in (1, 2, 3):  # protocol, service, flag -> stable hash in [0, 1)
        X[c] = X[c].astype(str).map(lambda v: (zlib.crc32(v.encode()) % 997) / 997.0)
    return X.to_numpy(dtype=np.float64)[keep], y[keep].to_numpy(dtype=np.int64)


def load_dataset(data_dir=DATA_DIR):
    """Return (X_train, y_train, X_test, y_test): float32 features in [0, 1], int64 labels."""
    tr, te = os.path.join(data_dir, "KDDTrain+.txt"), os.path.join(data_dir, "KDDTest+.txt")
    if os.path.exists(tr):
        Xtr, ytr = _read_nsl(tr)
        if os.path.exists(te):
            Xte, yte = _read_nsl(te)
        else:
            idx = np.random.default_rng(0).permutation(len(Xtr))
            cut = int(0.8 * len(idx))
            Xte, yte = Xtr[idx[cut:]], ytr[idx[cut:]]
            Xtr, ytr = Xtr[idx[:cut]], ytr[idx[:cut]]
        # Scaling fixed from the shared training set -> identical on server and every client.
        Ltr = np.log1p(np.clip(Xtr, 0, None))
        lo, hi = Ltr.min(0), Ltr.max(0)
        span = np.where(hi - lo < 1e-9, 1.0, hi - lo)
        scale = lambda A: np.clip((np.log1p(np.clip(A, 0, None)) - lo) / span, 0, 1).astype(np.float32)
        return scale(Xtr), ytr, scale(Xte), yte
    print("[data] NSL-KDD not found in data/ -> using SYNTHETIC data (demo only).")
    X, y = _synthetic()
    cut = int(0.8 * len(X))
    return X[:cut], y[:cut], X[cut:], y[cut:]


def partition(X, y, cid, n_clients=2, seed=42):
    idx = np.random.default_rng(seed).permutation(len(X))[cid::n_clients]
    return X[idx], y[idx]
