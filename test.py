# test.py — inference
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
parser.add_argument("--save_video", action="store_true", help="Save annotated output videos")
parser.add_argument("--video_out_dir", type=str, default="output_videos", help="Directory to save annotated videos")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDX_TO_CLASS = {0:"Negative", 1:"Fight", 2:"Collapse"}
FOLDERS = {"Collapse": os.path.join(args.input, "collapse_mp4s"),
           "Negative": os.path.join(args.input, "negatives")}

CLASS_COLORS = {
    "Negative": (0, 255, 0),   # green
    "Collapse": (0, 165, 255), # orange
}

class LSTMActionClassifier(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=256, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.attn = nn.Sequential(nn.Linear(hidden*2,128), nn.Tanh(), nn.Linear(128,1))
        self.classifier = nn.Sequential(nn.Linear(hidden*2,256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.4), nn.Linear(256, num_classes))
    def forward(self,x):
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

transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224,224)),
                                transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def pad_sequence(seq, length=args.sequence_length, feat_dim=FEAT_DIM):
    seq = np.array(seq)
    if seq.shape[0] >= length: return seq[:length].astype(np.float32)
    padlen = length - seq.shape[0]
    pad = np.tile(seq[-1], (padlen,1)).astype(np.float32)
    return np.vstack([seq.astype(np.float32), pad])

def draw_label(frame, text, x1, y1, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 4), font, font_scale, (255,255,255), thickness)

def predict_video(video_path, save_path=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Negative", [1.0,0.0,0.0], 0

    writer = None
    if save_path is not None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    tracker = DeepSort(max_age=30)
    buffers = defaultdict(list)
    all_probs = []
    track_pred = {}  # tid -> (label_str, conf)

    while True:
        ret, frame = cap.read()
        if not ret: break
        results = yolo(frame, verbose=False)[0]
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
                seq = np.array(buffers[tid][-args.sequence_length:])
                seq_t = torch.tensor(seq.astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(lstm(seq_t), dim=1)[0].cpu().numpy()
                all_probs.append(probs)
                pred_label = IDX_TO_CLASS[int(np.argmax(probs))]
                track_pred[tid] = (pred_label, float(np.max(probs)))
                buffers[tid] = buffers[tid][args.sequence_length//2:]

            if writer is not None:
                label_str, conf_val = track_pred.get(tid, ("Detecting...", 0.0))
                color = CLASS_COLORS.get(label_str, (200, 200, 200))
                cv2.rectangle(frame, (l, t), (r, b), color, 2)
                display = f"{label_str} {conf_val:.2f}" if conf_val > 0 else label_str
                draw_label(frame, display, l, t, color)

        if writer is not None:
            writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()

    for buf in buffers.values():
        if len(buf) >= args.sequence_length//3:
            seq = pad_sequence(np.array(buf), length=args.sequence_length)
            seq_t = torch.tensor(seq.astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(lstm(seq_t), dim=1)[0].cpu().numpy()
            all_probs.append(probs)
    if not all_probs:
        return "Negative", [1.0,0.0,0.0], 0
    avg = np.mean(np.stack(all_probs), axis=0)
    idx = int(np.argmax(avg))
    return IDX_TO_CLASS[idx], avg.tolist(), len(all_probs)

rows = []
class_stats = {c:{"correct":0,"total":0} for c in FOLDERS}
print("[INFO] starting inference\n")
for true_class, folder in FOLDERS.items():
    files = sorted(glob.glob(os.path.join(folder,"*.mp4")) + glob.glob(os.path.join(folder,"*.avi")))
    print(f"--- {true_class} ({len(files)})")
    for p in files:
        name = os.path.basename(p)

        save_path = None
        if args.save_video:
            save_path = os.path.join(args.video_out_dir, true_class.lower(), name)

        pred, probs, n = predict_video(p, save_path=save_path)
        correct = (pred == true_class)
        class_stats[true_class]["total"] += 1
        class_stats[true_class]["correct"] += int(correct)
        print(f" {'✓' if correct else '✗'} {name:<30} Pred:{pred:<8} Seqs:{n:3} [N:{probs[0]:.2f} C:{probs[2]:.2f}]")
        if save_path:
            print(f"   Video saved: {save_path}")
        rows.append({"video_name":name, "true_class":true_class, "predicted_class":pred, "correct": "✓" if correct else "✗",
                     "prob_negative":round(probs[0],4), "prob_collapse":round(probs[2],4), "sequences_used":n})
df = pd.DataFrame(rows)
df.to_csv(args.output, index=False)
print("[INFO] saved ->", args.output)
print("SUMMARY")
total_correct = sum(r["correct"]=="✓" for r in rows); total = len(rows)
for cls, stat in class_stats.items():
    acc = 100*stat["correct"]/stat["total"] if stat["total"] else 0.0
    print(f" {cls:<10} {stat['correct']}/{stat['total']} ({acc:.1f}%)")
print(f" OVERALL {total_correct}/{total} ({100*total_correct/total:.1f}%)")