# ReciBot — Tri-Model E-Waste Detection & AI Audit Suite

An end-to-end computer vision and environmental auditing system for **Electronic Waste (E-Waste)** detection across **77 UNU-KEYS categories**. The application executes **three distinct object detection architectures in parallel** on every input image—comparing accuracy, confidence, and latency side by side—and generates structured hazardous-material and precious-metal recovery audits.

---

## Core Models & Architecture

| Model | Paradigm | Backbone / Head | Trained Weights | Benchmark Role |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n** | Single-Stage, Anchor-Free | CSPDarknet (C2f) + Decoupled Head | `WasteDetector/runs/detect/train-8/weights/best.pt` | Production real-time engine (50 epochs, 65.09% mAP@0.50) |
| **YOLOv5s** | Single-Stage, Anchor-Based | CSPDarknet53 (C3) + Coupled Head | `WasteDetector/runs/yolov5/train/weights/best.pt` | Anchor-based baseline comparison |
| **Faster R-CNN** | Two-Stage Region Proposal | ResNet-50 + FPN + RoIAlign | `WasteDetector/runs/faster_rcnn/weights/best.pth` | High-capacity two-stage detector (Git LFS, ~333 MB) |

For full quantitative benchmarks, loss curves, precision-recall curves, and deployment analysis across all three models, see [MODELS_ANALYSIS.md](MODELS_ANALYSIS.md) and [MODELS_ANALYSIS.docx](MODELS_ANALYSIS.docx).

---

## Features

- **Simultaneous 3-Model Inference:** Runs YOLOv8, YOLOv5, and Faster R-CNN on the exact same frame (`POST /api/analyze_multi_models` and `POST /api/analyze_sample`) with per-model bounding boxes, confidence scores, latency (ms), and FPS.
- **77 E-Waste Classes & Valuation:** Detects consumer electronics, appliances, IT hardware, displays, and lighting (based on Roboflow Universe E-Waste Dataset v44, 19,613 images) and computes estimated recovery value (`₹`).
- **Hazardous Material Flagging:** Automatically flags high-risk components such as `Battery`, `CRT-Monitor`, `CRT-TV`, `Compact-Fluorescent-Lamps`, `Straight-Tube-Fluorescent-Lamp`, `Smoke-Detector`, `Air-Conditioner`, `Refrigerator`, `Freezer`, and `Dehumidifier`.
- **Multiple Input Modes:**
  - Bundled sample images (`pcb`, `battery`, `laptop`, `refrigerator`, `smartphone`)
  - Drag-and-drop image upload
  - Browser webcam snapshot & live video feed (`/video_feed`) with switchable active model
  - Mobile capture & desktop sync (`/mobile`, `/api/mobile_upload`, `/api/desktop_sync`)
- **Environmental Impact & Recycling Reports:** Uses **Google Gemini** (`google-genai`, `gemini-2.5-flash`) when `GEMINI_API_KEY` is configured—exclusively for generating markdown environmental & regulatory compliance reports from detected classes—with a built-in technical fallback report generator when no API key is set.
- **Scan Inventory Log:** Persists scan results and annotated snapshots to `inventory.json` and `WasteDetector/static/uploads/`.
- **Dual UIs:** Includes both the primary **Flask Web Dashboard** (`web_app.py`) and an alternative **Streamlit Dashboard** (`streamlit_app.py`).

---

## Repository Structure

```text
Ewaste-dection-trimodel/
├── MODELS_ANALYSIS.md                  # Detailed 3-model evaluation & architectural report
├── MODELS_ANALYSIS.docx                # Formatted Word benchmark report with figures
├── start_web_app.bat                   # Windows launcher for Flask Tri-Model Web Dashboard
├── start_streamlit_app.bat             # Windows launcher for Streamlit Tri-Model Dashboard
├── start_training_yolov5.bat           # Start YOLOv5 training
├── resume_training_yolov5.bat          # Resume YOLOv5 training
├── start_training_faster_rcnn.bat      # Start Faster R-CNN training
├── resume_training_faster_rcnn.bat     # Resume Faster R-CNN training
└── WasteDetector/
    ├── web_app.py                      # Main Flask backend & tri-model inference server
    ├── streamlit_app.py                # Alternative Streamlit tri-model UI
    ├── requirements.txt                # Python dependencies
    ├── data.yaml                       # 77-class dataset configuration
    ├── Train_EWaste.py                 # YOLOv8n training script
    ├── Train_YOLOv5.py                 # YOLOv5 training script
    ├── Evaluate_YOLOv5.py              # YOLOv5 evaluation script
    ├── Predict_YOLOv5.py               # YOLOv5 inference script
    ├── Train_FasterRCNN.py             # Faster R-CNN training script
    ├── Evaluate_FasterRCNN.py          # Faster R-CNN COCO/VOC mAP evaluation script
    ├── Predict_FasterRCNN.py           # Faster R-CNN inference script
    ├── dataset_faster_rcnn.py          # PyTorch Dataset loader for Faster R-CNN
    ├── templates/
    │   ├── index.html                  # Tri-Model Web Dashboard UI
    │   └── mobile.html                 # Mobile camera capture UI
    ├── static/
    │   ├── css/style.css
    │   ├── js/main.js
    │   └── samples/                    # Sample test images
    └── runs/
        ├── detect/train-8/weights/best.pt      # Trained YOLOv8n weights
        ├── yolov5/train/weights/best.pt        # Trained YOLOv5s weights
        └── faster_rcnn/weights/best.pth        # Trained Faster R-CNN weights (Git LFS)
```

---

## Setup & Installation

### 1. Clone with Git LFS
Because `WasteDetector/runs/faster_rcnn/weights/best.pth` (~333 MB) is tracked with **Git LFS**, clone with Git LFS enabled (downloading the repo as a `.zip` only fetches a 134-byte LFS pointer file):

```bash
git lfs install
git clone https://github.com/Nikhilsakpal07/Ewaste-dection-trimodel.git
cd Ewaste-dection-trimodel
```

If you already cloned without LFS, run:

```bash
git lfs pull
```

### 2. Install Python Dependencies

```bash
cd WasteDetector
pip install -r requirements.txt
```

*(Optional)* Set your Google Gemini API key to enable live LLM-generated environmental audit reports:

```bash
# PowerShell
$env:GEMINI_API_KEY="your-api-key"

# bash
export GEMINI_API_KEY="your-api-key"
```

---

## Running the Application

### Option A: Flask Tri-Model Web Dashboard (Primary)
From the repository root on Windows, run `start_web_app.bat`, or launch directly:

```bash
cd WasteDetector
python web_app.py
```

Open **http://localhost:5000** in your browser.

### Option B: Streamlit Tri-Model Dashboard
From the repository root on Windows, run `start_streamlit_app.bat`, or launch directly:

```bash
cd WasteDetector
streamlit run streamlit_app.py
```

---

## Training & Evaluation Scripts

- **YOLOv8:** `python WasteDetector/Train_EWaste.py`
- **YOLOv5:** `python WasteDetector/Train_YOLOv5.py` | `python WasteDetector/Evaluate_YOLOv5.py` | `python WasteDetector/Predict_YOLOv5.py`
- **Faster R-CNN:** `python WasteDetector/Train_FasterRCNN.py` | `python WasteDetector/Evaluate_FasterRCNN.py` | `python WasteDetector/Predict_FasterRCNN.py`

Update dataset paths in `WasteDetector/data.yaml` before training on a local copy of the dataset.

---

## Dataset Attribution

Trained on the **E-Waste Dataset (v44, 77 classes, 19,613 images)** from Roboflow Universe ([CC BY 4.0](https://universe.roboflow.com/electronic-waste-detection/e-waste-dataset-r0ojc/dataset/44)), structured around the UNU-KEYS e-waste classification taxonomy. See `WasteDetector/README.dataset.txt` for full dataset citations.
