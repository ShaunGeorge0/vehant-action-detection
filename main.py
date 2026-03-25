# main.py — improved preprocessing
import os
import glob
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import defaultdict
import random

FEAT_DIM = 1280

def build_feature_extractor(device):
    base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    extractor = nn.Sequential(base.features, base.avgpool, nn.Flatten())
    extractor.to(device).eval()
    for p in extractor.parameters():
        p.requires_grad = False
    return extractor

def augment_image(img):
    # img: numpy BGR uint8
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    if random.random() < 0.5:
        # color jitter-like: brightness
        factor = 0.8 + 0.4 * random.random()
        img = np.clip(img * factor, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        # small rotation
        h, w = img.shape[:2]
        ang = random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((w/2,h/2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.2:
        # scale/zoom
        h,w = img.shape[:2]
        scale = 1.0 + random.uniform(-0.1, 0.1)
        nh, nw = int(h*scale), int(w*scale)
        img = cv2.resize(img, (nw, nh))
        # center crop/pad back to original
        if scale >= 1.0:
            # crop center
            y0 = (nh - h)//2
            x0 = (nw - w)//2
            img = img[y0:y0+h, x0:x0+w]
        else:
            # pad
            top = (h - nh)//2
            left = (w - nw)//2
            pad_img = np.zeros((h, w, 3), dtype=np.uint8)
            pad_img[top:top+nh, left:left+nw] = img
            img = pad_img
    return img

def pad_sequence(seq, length=16, feat_dim=FEAT_DIM):
    seq = np.array(seq)
    if seq.shape[0] >= length:
        return seq[:length].astype(np.float32)
    pad_len = length - seq.shape[0]
    pad = np.zeros((pad_len, feat_dim), dtype=np.float32)
    return np.vstack([seq.astype(np.float32), pad])

def build_feature_sequences_for_video(
    video_path, yolo, tracker, feat_extractor, device,
    sequence_length=16, stride=8, min_conf=0.25, min_area=500,
    augment=False, make_dense_for_short=True
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return []

    # count frames quickly to detect short videos
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # for very short videos, we will use stride=1 to maximize windows
    if make_dense_for_short and frame_count <= sequence_length * 3:
        use_stride = 1
    else:
        use_stride = max(1, stride)

    buffers = defaultdict(list)
    sequences = []
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = yolo(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls = int(box.cls[0]); conf = float(box.conf[0])
            if cls != 0 or conf < min_conf: continue
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            if (x2-x1)*(y2-y1) < min_area: continue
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

            if augment:
                crop = augment_image(crop)

            img = transform(crop).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = feat_extractor(img).squeeze(0).cpu().numpy()

            buffers[tid].append(feat)

            # Emit windows using stride
            if len(buffers[tid]) >= sequence_length:
                # take current window
                seq = buffers[tid][-sequence_length:]
                sequences.append(np.array(seq))
                # drop oldest `use_stride` frames so windows slide by stride
                if use_stride >= sequence_length:
                    # in case stride insane, reset buffer
                    buffers[tid] = []
                else:
                    buffers[tid] = buffers[tid][use_stride:]

    cap.release()

    # pad leftover buffers (if reasonably long)
    for buf in buffers.values():
        if len(buf) >= sequence_length // 3:   # shorter threshold to keep something
            sequences.append(pad_sequence(np.array(buf), length=sequence_length))

    return sequences


def process_class(videos, label_name, out_dir, yolo, tracker_factory,
                  feat_extractor, device, args, augment=False):
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    # class-specific thresholds (more permissive for fights)
    if label_name.lower().startswith("fight"):
        min_conf = args.fight_min_conf
        min_area = args.fight_min_area
    else:
        min_conf = args.min_conf
        min_area = args.min_area

    for vid in videos:
        base = os.path.splitext(os.path.basename(vid))[0]
        tracker = tracker_factory()
        print(f"[{label_name}] {os.path.basename(vid)}")
        seqs = build_feature_sequences_for_video(
            vid, yolo, tracker, feat_extractor, device,
            sequence_length=args.sequence_length, stride=args.stride,
            min_conf=min_conf, min_area=min_area,
            augment=augment, make_dense_for_short=True
        )
        if seqs:
            # pad all sequences to uniform shape
            seqs = [pad_sequence(np.array(s), length=args.sequence_length) for s in seqs]
            seqs_array = np.stack(seqs)
            path = os.path.join(out_dir, f"{base}.npy")
            np.save(path, seqs_array)
            print(f"  → {len(seqs_array)} sequences saved to {path}")
            saved += 1
        else:
            print("  No valid sequences found.")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="dataset")
    parser.add_argument("--out_dir", type=str, default="processed")
    parser.add_argument("--sequence_length", type=int, default=16)   # shorter now
    parser.add_argument("--stride", type=int, default=8)             # 50% overlap by default
    parser.add_argument("--min_conf", type=float, default=0.25)
    parser.add_argument("--min_area", type=int, default=600)
    parser.add_argument("--fight_min_conf", type=float, default=0.18)
    parser.add_argument("--fight_min_area", type=int, default=300)
    parser.add_argument("--yolo_weights", type=str, default="yolov8n.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    yolo = YOLO(args.yolo_weights)
    feat_extractor = build_feature_extractor(device)
    tracker_factory = lambda: DeepSort(max_age=30)

    fight_out = os.path.join(args.out_dir, "positives", "fight")
    collapse_out = os.path.join(args.out_dir, "positives", "collapse")
    neg_out = os.path.join(args.out_dir, "negatives")

    fight_vids = sorted(glob.glob(os.path.join(args.raw_dir, "fight_mp4s", "*.mp4")))
    collapse_vids = sorted(glob.glob(os.path.join(args.raw_dir, "collapse_mp4s", "*.mp4")))
    neg_vids = sorted(glob.glob(os.path.join(args.raw_dir, "negatives", "*.mp4")))

    print(f"Fight: {len(fight_vids)}  Collapse: {len(collapse_vids)}  Negative: {len(neg_vids)}\n")

    n1 = process_class(fight_vids, "fight", fight_out, yolo, tracker_factory, feat_extractor, device, args, augment=True)
    n2 = process_class(collapse_vids, "collapse", collapse_out, yolo, tracker_factory, feat_extractor, device, args, augment=False)
    n3 = process_class(neg_vids, "negative", neg_out, yolo, tracker_factory, feat_extractor, device, args, augment=False)

    print(f"\nDone. fight={n1}  collapse={n2}  negative={n3}")

if __name__ == "__main__":
    main()