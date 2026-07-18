"""
train.py

Trains a PyTorch LSTM to classify sign-language sequences produced by the
data-collection pipeline. Each sample is a (SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE)
array of normalized pose + hand landmarks (see landmark_extractor.py).

Pipeline:
    1. Load every data/sequences/<LABEL>/*.npy into memory.
    2. Stratified 70/15/15 train/val/test split (see config.*_SPLIT).
    3. Light augmentation on the training set only (small data: 25 samples/sign).
    4. Train a 2-layer LSTM with early stopping on validation loss.
    5. Report test accuracy + per-class report, save a confusion matrix
       and the best model (+ label map) into models/.

Usage:
    python train.py                 # sensible defaults
    python train.py --epochs 150 --hidden 160 --no-augment
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import matplotlib
matplotlib.use("Agg")  # headless: we only save figures, never display
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import config

SEED = 42
EXP_SHAPE = (config.SEQUENCE_LENGTH, config.FEATURE_VECTOR_SIZE)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_dataset():
    """Loads all sequences into X (N, T, F) float32 and y (N,) int64."""
    X, y = [], []
    for label in config.LABELS:
        folder = os.path.join(config.DATA_DIR, label)
        if not os.path.isdir(folder):
            print(f"  [WARN] missing folder for {label!r}, skipping")
            continue
        for fn in sorted(f for f in os.listdir(folder) if f.endswith(".npy")):
            arr = np.load(os.path.join(folder, fn))
            if arr.shape != EXP_SHAPE:
                print(f"  [WARN] bad shape {arr.shape} in {label}/{fn}, skipping")
                continue
            X.append(arr.astype(np.float32))
            y.append(config.LABEL_MAP[label])
    if not X:
        raise RuntimeError("No sequences loaded — run data collection first.")
    return np.stack(X), np.array(y, dtype=np.int64)


def _coord_indices():
    """Index arrays for x / y / z coordinates within the 258-D feature vector.

    Layout (see landmark_extractor.py): pose = 33 pts x (x,y,z,visibility),
    then left hand = 21 x (x,y,z), then right hand = 21 x (x,y,z).
    Visibility columns are deliberately left out — we never augment those.
    """
    x_idx, y_idx, z_idx = [], [], []
    for i in range(33):                      # pose, stride 4
        b = i * 4
        x_idx.append(b); y_idx.append(b + 1); z_idx.append(b + 2)
    for start in (132, 195):                 # left then right hand, stride 3
        for j in range(21):
            b = start + j * 3
            x_idx.append(b); y_idx.append(b + 1); z_idx.append(b + 2)
    return np.array(x_idx), np.array(y_idx), np.array(z_idx)


X_IDX, Y_IDX, Z_IDX = _coord_indices()


def augment_sequence(seq, rng, noise_std=0.03, max_rot_deg=15.0,
                     scale_range=(0.8, 1.25), speed_range=(0.7, 1.4),
                     shift_frac=0.25, drop_prob=0.05, hand_drop_prob=0.15):
    """Label-preserving augmentation of one (T, 258) sequence.

    Simulates the variation the model actually meets live — different signing
    speed, timing within the window, body angle, distance, and MediaPipe
    detection dropouts — so it stops relying on quirks of the single
    recording session. Live windows are cut by a sliding state machine, not a
    countdown, so the sign can sit anywhere in the 30 frames and span more or
    fewer of them than it did at collection time; the speed + shift resample
    below covers exactly that.

    Rotation and scaling map (0,0,0) -> (0,0,0), so 'missing landmark' zero
    blocks stay exactly zero; noise is masked to non-zero values for the same
    reason (a missing hand must keep looking missing).
    """
    seq = seq.astype(np.float32, copy=True)
    T = seq.shape[0]

    # --- Temporal: speed change + shift of the sign within the window ------
    # Resample a source span of length T*speed onto T output frames and slide
    # its center by up to shift_frac*T. Indices are clipped, so anything past
    # the clip boundary holds the first/last frame — which is realistic (rest
    # before/after the sign) and also what a live frame-rate mismatch looks
    # like when the browser delivers frames slower than the collector did.
    span = T * rng.uniform(*speed_range)
    mid = (T - 1) / 2.0 + rng.uniform(-shift_frac, shift_frac) * T
    src = np.clip(np.linspace(mid - span / 2.0, mid + span / 2.0, T), 0, T - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    frac = (src - lo).astype(np.float32)[:, None]
    seq = seq[lo] * (1.0 - frac) + seq[hi] * frac

    # --- Spatial: in-plane rotation about the camera axis ------------------
    theta = np.radians(rng.uniform(-max_rot_deg, max_rot_deg))
    c, s = np.cos(theta), np.sin(theta)
    x, y = seq[:, X_IDX].copy(), seq[:, Y_IDX].copy()
    seq[:, X_IDX] = x * c - y * s
    seq[:, Y_IDX] = x * s + y * c

    # --- Spatial: uniform scale (distance from camera) ---------------------
    f = rng.uniform(*scale_range)
    seq[:, X_IDX] *= f
    seq[:, Y_IDX] *= f
    seq[:, Z_IDX] *= f

    # --- Coordinate jitter, masked so zeros stay zero ----------------------
    mask = (seq != 0).astype(np.float32)
    seq += rng.normal(0.0, noise_std, seq.shape).astype(np.float32) * mask

    # --- Frame dropout: hold the previous frame (mimics detection glitches)-
    for t in range(1, T):
        if rng.random() < drop_prob:
            seq[t] = seq[t - 1]

    # --- Hand dropout: zero one hand block for a short contiguous run ------
    # Live, MediaPipe regularly loses a hand for a few frames (motion blur,
    # hand at the frame edge). A lost hand is all-zeros in the feature vector,
    # so train on exactly that.
    if rng.random() < hand_drop_prob:
        h0, h1 = (132, 195) if rng.random() < 0.5 else (195, 258)
        run = int(rng.integers(3, 11))
        t0 = int(rng.integers(0, max(T - run, 1)))
        seq[t0:t0 + run, h0:h1] = 0.0

    return seq


class SequenceDataset(Dataset):
    """Wraps (X, y) with optional on-the-fly augmentation for the train split."""

    def __init__(self, X, y, augment=False, seed=SEED):
        self.X = X  # keep as numpy; augmentation runs in numpy
        self.y = torch.from_numpy(y)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            x = augment_sequence(x, self.rng)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), self.y[i]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SignLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)      # (B, T, H)
        return self.head(out[:, -1, :])   # classify from the last time step


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over `loader`. Trains if optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def save_confusion_matrix(y_true, y_pred, labels, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Train the sign-language LSTM.")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--patience", type=int, default=30,
                   help="early-stopping patience on val loss")
    p.add_argument("--no-augment", action="store_true",
                   help="disable training-set augmentation")
    args = p.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # ---- Load & split -----------------------------------------------------
    print("Loading dataset...")
    X, y = load_dataset()
    print(f"  {len(X)} sequences | shape {X.shape[1:]} | {len(config.LABELS)} classes")

    # 70 / 15 / 15 stratified. Second split carves val+test in two.
    test_frac = config.TEST_SPLIT
    val_frac = config.VAL_SPLIT / (config.TRAIN_SPLIT + config.VAL_SPLIT)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(config.VAL_SPLIT + test_frac),
        stratify=y, random_state=SEED,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=(test_frac / (config.VAL_SPLIT + test_frac)),
        stratify=y_tmp, random_state=SEED,
    )
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    augment = not args.no_augment
    train_ds = SequenceDataset(X_train, y_train, augment=augment)
    val_ds = SequenceDataset(X_val, y_val)
    test_ds = SequenceDataset(X_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # ---- Model ------------------------------------------------------------
    model = SignLSTM(
        input_size=config.FEATURE_VECTOR_SIZE,
        hidden_size=args.hidden,
        num_classes=len(config.LABELS),
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    # Inverse-frequency class weights: the dataset is imbalanced (some signs
    # have 50 samples, others 25). Without this the 50-sample classes get a
    # higher effective prior and dominate at inference — which shows up live as
    # a few signs (e.g. THERE, NAME) acting as catch-alls for ambiguous frames.
    class_counts = np.bincount(y_train, minlength=len(config.LABELS))
    class_weights = len(y_train) / (len(config.LABELS) * np.maximum(class_counts, 1))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"  class weights: min={class_weights.min():.2f} max={class_weights.max():.2f} "
          f"(counts {class_counts.min()}-{class_counts.max()}/class)")
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    best_path = os.path.join(config.MODEL_DIR, "sign_lstm.pt")

    # ---- Train with early stopping ---------------------------------------
    print(f"\nTraining for up to {args.epochs} epochs "
          f"(augment={'on' if augment else 'off'})...")
    best_val_loss = float("inf")
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        marker = ""
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
            marker = "  *best"
        else:
            epochs_no_improve += 1

        if epoch % 5 == 0 or marker:
            print(f"  epoch {epoch:3d} | "
                  f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}{marker}")

        if epochs_no_improve >= args.patience:
            print(f"  early stop at epoch {epoch} "
                  f"(no val improvement for {args.patience} epochs)")
            break

    # ---- Evaluate best model on test set ---------------------------------
    model.load_state_dict(torch.load(best_path, map_location=device))
    y_pred, y_true = predict(model, test_loader, device)
    test_acc = (y_pred == y_true).mean()

    print("\n" + "=" * 60)
    print(f"TEST ACCURACY: {test_acc:.3f}")
    print("=" * 60)
    print(classification_report(
        y_true, y_pred,
        labels=range(len(config.LABELS)),
        target_names=config.LABELS,
        zero_division=0,
    ))

    cm_path = os.path.join(config.MODEL_DIR, "confusion_matrix.png")
    save_confusion_matrix(y_true, y_pred, config.LABELS, cm_path)

    # Bundle everything needed for inference alongside the weights.
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": config.LABELS,
            "hparams": {
                "input_size": config.FEATURE_VECTOR_SIZE,
                "hidden_size": args.hidden,
                "num_layers": args.layers,
                "dropout": args.dropout,
            },
            "test_accuracy": float(test_acc),
        },
        best_path,
    )
    print(f"\nSaved model      -> {best_path}")
    print(f"Saved confusion  -> {cm_path}")


if __name__ == "__main__":
    main()
