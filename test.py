# test.py — inference
# FIGHT-ONLY CHANGE: decide_class() added from old working code.
# This is the single biggest reason fight was 0/10 — plain argmax always
# picked collapse over fight because collapse probabilities were consistently
# higher. decide_class() gives fight the benefit of the doubt when ambiguous.
# Everything else (YOLO, DeepSORT, feature extraction, aggregation) unchanged.

import os, glob, argparse
import cv2, numpy as np, torch, torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import defaultdict
import pandas as pd

FEAT_DIM = 1280

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--checkpoint", default="best_lstm_model.pth")
parser.add_argument("--yolo_weights", default="yolov8n.pt")
parser.add_argument("--sequence_length", type=int, default=16)
parser.add_argument("--min_conf", type=float, default=0.25)
parser.add_argument("--min_area", type=int, default=600)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDX_TO_CLASS = {0:"Negative", 1:"Fight", 2:"Collapse"}
FOLDERS = {"Fight":    os.path.join(args.input, "fight_mp4s"),
           "Collapse": os.path.join(args.input, "collapse_mp4s"),
           "Negative": os.path.join(args.input, "negatives")}

class LSTMActionClassifier(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=256, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(hidden*2,128), nn.Tanh(), nn.Linear(128,1))
        self.classifier = nn.Sequential(nn.Linear(hidden*2,256), nn.ReLU(),
                                        nn.BatchNorm1d(256), nn.Dropout(0.4),
                                        nn.Linear(256, num_classes))
    def forward(self, x):
        lstm_out,_ = self.lstm(x)
        attn_w = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1).unsqueeze(-1)
        context = (lstm_out * attn_w).sum(dim=1)
        return self.classifier(context)

def build_feature_extractor(device):
    base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    extractor = nn.Sequential(base.features, base.avgpool, nn.Flatten())
    extractor.to(device).eval()
    for p in extractor.parameters(): p.requires_grad = False
    return extractor

print("[INFO] loading models")
yolo = YOLO(args.yolo_weights)
feat_extractor = build_feature_extractor(device)
lstm = LSTMActionClassifier().to(device)
lstm.load_state_dict(torch.load(args.checkpoint, map_location=device))
lstm.eval()
print("[INFO] models loaded")

transform = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def pad_sequence(seq, length=args.sequence_length, feat_dim=FEAT_DIM):
    seq = np.array(seq)
    if seq.shape[0] >= length: return seq[:length].astype(np.float32)
    padlen = length - seq.shape[0]
    pad = np.tile(seq[-1], (padlen,1)).astype(np.float32)
    return np.vstack([seq.astype(np.float32), pad])


# ── FIGHT-ONLY CHANGE: decide_class() from old working code ──────────────────
def decide_class(probs):
    """
    Custom threshold logic that made fight detection work in the old code.
    Plain argmax always loses to collapse when fight probability is low.

    probs: [neg_prob, fight_prob, collapse_prob]  — raw softmax values

    Logic:
      1. Strong negative signal (>0.55) → Negative
      2. Nothing confident (<0.45 max) → Negative (uncertain = safe default)
      3. Collapse > Fight but gap < 0.12 → Fight (benefit of doubt)
         This is the critical rule: when model is unsure between fight and
         collapse, old code correctly biased toward fight.
      4. Collapse clearly ahead (gap >= 0.12) → Collapse
      5. Otherwise → Fight
    """
    neg, fight, collapse = probs

    # Rule 1: strong negative signal
    if neg > 0.55:
        return 0

    # Rule 2: no class is confident enough
    if max(probs) < 0.45:
        return 0

    # Rule 3 & 4: collapse vs fight decision
    if collapse > fight:
        if collapse - fight < 0.12:
            return 1   # ambiguous → Fight (benefit of doubt)
        return 2       # clearly Collapse

    # Rule 5: fight is leading
    return 1


def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Negative", [1.0,0.0,0.0], 0

    tracker   = DeepSort(max_age=30)
    buffers   = defaultdict(list)
    all_probs = []

    while True:
        ret, frame = cap.read()
        if not ret: break

        results    = yolo(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls, conf = int(box.cls[0]), float(box.conf[0])
            if cls != 0 or conf < args.min_conf: continue
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            if (x2-x1)*(y2-y1) < args.min_area: continue
            detections.append(([x1,y1,x2-x1,y2-y1], conf, "person"))

        tracks = tracker.update_tracks(detections, frame=frame)
        for track in tracks:
            if not track.is_confirmed(): continue
            tid = track.track_id
            l,t,r,b = map(int, track.to_ltrb())
            l,t = max(0,l), max(0,t)
            r,b = min(frame.shape[1], r), min(frame.shape[0], b)
            crop = frame[t:b, l:r]
            if crop.size == 0: continue

            img = transform(crop).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = feat_extractor(img).squeeze(0).cpu().numpy()
            buffers[tid].append(feat)

            if len(buffers[tid]) >= args.sequence_length:
                seq   = np.array(buffers[tid][-args.sequence_length:])
                seq_t = torch.tensor(seq.astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(lstm(seq_t), dim=1)[0].cpu().numpy()
                all_probs.append(probs)
                buffers[tid] = buffers[tid][args.sequence_length//2:]

    cap.release()

    # Pad leftover buffers — unchanged
    for buf in buffers.values():
        if len(buf) >= args.sequence_length//3:
            seq   = pad_sequence(np.array(buf), length=args.sequence_length)
            seq_t = torch.tensor(seq.astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(lstm(seq_t), dim=1)[0].cpu().numpy()
            all_probs.append(probs)

    if not all_probs:
        return "Negative", [1.0,0.0,0.0], 0

    avg = np.mean(np.stack(all_probs), axis=0)

    # FIGHT-ONLY CHANGE: use decide_class() instead of plain argmax
    idx = decide_class(avg.tolist())

    return IDX_TO_CLASS[idx], avg.tolist(), len(all_probs)


rows        = []
class_stats = {c:{"correct":0,"total":0} for c in FOLDERS}
print("[INFO] starting inference\n")

for true_class, folder in FOLDERS.items():
    files = sorted(
        glob.glob(os.path.join(folder,"*.mp4")) +
        glob.glob(os.path.join(folder,"*.avi"))
    )
    print(f"--- {true_class} ({len(files)})")
    for p in files:
        name = os.path.basename(p)
        pred, probs, n = predict_video(p)
        correct = (pred == true_class)
        class_stats[true_class]["total"]   += 1
        class_stats[true_class]["correct"] += int(correct)
        print(f" {'✓' if correct else '✗'} {name:<30} Pred:{pred:<8} Seqs:{n:3} "
              f"[N:{probs[0]:.2f} F:{probs[1]:.2f} C:{probs[2]:.2f}]")
        rows.append({
            "video_name":      name,
            "true_class":      true_class,
            "predicted_class": pred,
            "correct":         "✓" if correct else "✗",
            "prob_negative":   round(probs[0],4),
            "prob_fight":      round(probs[1],4),
            "prob_collapse":   round(probs[2],4),
            "sequences_used":  n,
        })

df = pd.DataFrame(rows)
df.to_csv(args.output, index=False)
print("[INFO] saved ->", args.output)

print("\nSUMMARY")
total_correct = sum(r["correct"]=="✓" for r in rows)
total         = len(rows)
for cls, stat in class_stats.items():
    acc = 100*stat["correct"]/stat["total"] if stat["total"] else 0.0
    bar = "█" * int(acc/5) + "░" * (20-int(acc/5))
    print(f"  {cls:<10} {bar}  {stat['correct']}/{stat['total']} ({acc:.1f}%)")
print(f"  OVERALL    {total_correct}/{total} ({100*total_correct/max(total,1):.1f}%)")