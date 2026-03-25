# train.py — updated
import os, random
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter
from tqdm import tqdm
import copy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 16    # must match main.py
FEAT_DIM = 1280
NUM_CLASSES = 3
BATCH_SIZE = 16
EPOCHS = 40
LR = 1e-3
PATIENCE = 6
CHECKPOINT = "best_lstm_model.pth"

PROCESSED_DIR = "processed"
LABEL_DIRS = {1: os.path.join(PROCESSED_DIR, "positives", "fight"),
              2: os.path.join(PROCESSED_DIR, "positives", "collapse"),
              0: os.path.join(PROCESSED_DIR, "negatives")}
LABEL_NAMES = {0:"Negative",1:"Fight",2:"Collapse"}

print(f"[INFO] Device: {DEVICE}")

class LSTMActionClassifier(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=256, num_classes=NUM_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(hidden*2, 128), nn.Tanh(), nn.Linear(128,1))
        self.classifier = nn.Sequential(nn.Linear(hidden*2, 256), nn.ReLU(),
                                        nn.BatchNorm1d(256), nn.Dropout(0.4),
                                        nn.Linear(256, num_classes))
    def forward(self,x):
        lstm_out,_ = self.lstm(x)
        attn_w = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1).unsqueeze(-1)
        context = (lstm_out * attn_w).sum(dim=1)
        return self.classifier(context)

class SequenceDataset(Dataset):
    def __init__(self, samples, training=True):
        self.samples = samples
        self.training = training
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        # on-the-fly augment for training: small gaussian noise and temporal jitter
        if self.training:
            if random.random() < 0.3:
                # feature-level gaussian noise
                seq = seq + np.random.normal(0, 1e-3, seq.shape)
            if random.random() < 0.2:
                # temporal jitter: shift sequence within itself
                shift = random.randint(-2,2)
                if shift>0:
                    seq = np.vstack([seq[shift:], np.tile(seq[-1], (shift,1))])
                elif shift<0:
                    s = -shift
                    seq = np.vstack([np.tile(seq[0], (s,1)), seq[:-s]])
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def load_video_list():
    videos = []
    for label, folder in LABEL_DIRS.items():
        if not os.path.exists(folder):
            raise RuntimeError(f"Missing folder: {folder}")
        files = [f for f in os.listdir(folder) if f.endswith(".npy")]
        for f in files:
            videos.append((os.path.join(folder,f), label))
    return videos

def flatten_videos(video_list):
    samples = []
    for path,label in video_list:
        data = np.load(path)   # (N, SEQ_LEN, FEAT_DIM)
        for seq in data:
            # ensure correct shape; pad if needed
            if seq.shape[0] != SEQ_LEN:
                pad_len = SEQ_LEN - seq.shape[0]
                if pad_len > 0:
                    pad = np.zeros((pad_len, FEAT_DIM), dtype=np.float32)
                    seq = np.vstack([seq, pad])
                else:
                    seq = seq[:SEQ_LEN]
            samples.append((seq.astype(np.float32), label))
    random.shuffle(samples)
    return samples

def synthetic_balance(train_samples):
    # balance classes by augmenting underrepresented classes (especially Fight)
    counts = Counter(s[1] for s in train_samples)
    maxc = max(counts.values())
    augmented = []
    class_buckets = {c: [s for s in train_samples if s[1]==c] for c in counts}
    for c, items in class_buckets.items():
        if len(items) == 0: continue
        while len(items) + len(augmented) < maxc and len(items) < maxc:
            # sample random sequence and augment it
            seq, lab = random.choice(items)
            # temporal cropping / repeat augmentation
            s = copy.deepcopy(seq)
            # random temporal crop or repeat
            if random.random() < 0.6:
                # random crop + pad back to SEQ_LEN
                start = random.randint(0, max(0, SEQ_LEN//2))
                crop = s[start:start + SEQ_LEN//2]
                pad_len = SEQ_LEN - crop.shape[0]
                if pad_len>0:
                    pad = np.vstack([crop, np.tile(crop[-1], (pad_len,1))])
                else:
                    pad = crop[:SEQ_LEN]
                s = pad
            # add slight gaussian
            s = s + np.random.normal(0, 1e-3, s.shape)
            augmented.append((s.astype(np.float32), lab))
            if len(items) + len(augmented) >= maxc:
                break
    train_samples += augmented
    random.shuffle(train_samples)
    return train_samples

def make_weighted_sampler(samples):
    labels = [s[1] for s in samples]
    counts = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

def run_epoch(model, loader, criterion, optimizer=None, training=True):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for x,y in tqdm(loader, desc="train" if training else "val", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return total_loss / max(1, len(loader)), 100 * correct / max(1, total)

def train():
    videos = load_video_list()
    random.shuffle(videos)
    split = int(0.8 * len(videos))
    train_videos = videos[:split]; val_videos = videos[split:]
    train_samples = flatten_videos(train_videos)
    val_samples = flatten_videos(val_videos)
    print("Train distribution:", Counter([s[1] for s in train_samples]))

    # synthetic balance if fight underrepresented
    train_samples = synthetic_balance(train_samples)

    sampler = make_weighted_sampler(train_samples)
    train_loader = DataLoader(SequenceDataset(train_samples, training=True), batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(SequenceDataset(val_samples, training=False), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)

    counts = Counter(s[1] for s in train_samples)
    total = sum(counts.values())
    class_weights = torch.tensor([total / counts[i] for i in range(NUM_CLASSES)], dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = LSTMActionClassifier().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_val = float('inf'); no_improve = 0
    for epoch in range(1, EPOCHS+1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, training=True)
        vl_loss, vl_acc = run_epoch(model, val_loader, criterion, training=False)
        scheduler.step(vl_loss)
        print(f" Train Loss {tr_loss:.4f} Acc {tr_acc:.1f}%")
        print(f" Val   Loss {vl_loss:.4f} Acc {vl_acc:.1f}%")
        if vl_loss < best_val:
            best_val = vl_loss; no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT)
            print("Saved best model.")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping")
                break
    print("Training complete. Best val loss:", best_val)

if __name__ == "__main__":
    train()