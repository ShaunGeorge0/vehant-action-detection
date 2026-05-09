# Video Event Detection System — AI-Based Abnormal Activity Recognition

This project presents an end-to-end **video event detection system** designed to automatically identify abnormal human activities in short video clips and classify them into one of two categories:

- **Collapse** – sudden fall or medical emergency-like collapse  
- **Negative** – normal activities with no abnormal events  

Given a folder of unseen video clips, the system performs inference and generates a structured CSV file containing predictions for each video as per the required submission format.

---

## 🚀 Overall Approach

The solution is built as a **spatio-temporal deep learning pipeline** that captures both spatial features (appearance) and temporal dynamics (motion across frames).

### 🔁 Pipeline Overview

Video Input  
→ Frame Extraction & Temporal Sampling (fixed-length sequence)  
→ CNN Feature Extraction (EfficientNet-B0 pretrained on ImageNet)  
→ Temporal Modeling (Bidirectional LSTM)  
→ Attention Mechanism (frame importance weighting)  
→ Fully Connected Classifier  
→ Output Prediction (CSV format)

---

## 🗂 Dataset Organization

The dataset is structured into class-wise directories for clarity and training efficiency:
dataset/
├── collapse_mp4s/
├── negatives/
└── action_challenge.csv


- **collapse folder** contains video clips of collapse events along with optional bounding box annotations (`.txt`)  
- **negative folder** contains normal activity videos  
- When annotations are unavailable, the system automatically performs full-frame inference  

---

## 🧠 Model Architecture

- **Backbone:** EfficientNet-B0 (pre-trained on ImageNet)  
- **Temporal Model:** Bidirectional LSTM  
- **Attention Layer:** Highlights important temporal frames  
- **Classifier:** Fully connected neural network  
- **Best Model:** Saved as `best_lstm_model.pth`  

This hybrid design enables robust learning of both spatial context and motion patterns in videos.

---

## ⚙️ Preprocessing Pipeline

The preprocessing module handles:

- Video decoding using OpenCV  
- Frame extraction and resizing  
- Fixed-length frame sampling  
- ROI-based cropping using annotations (if available)  
- Feature preparation for temporal modeling  

This ensures consistent input representation across all videos.

---

## 🧪 Inference Pipeline (Required for Evaluation)

The evaluation is performed using a single script:

## ▶️ Run Command

```bash
python test.py --input <path_to_video_folder> --output <output_csv_path>
