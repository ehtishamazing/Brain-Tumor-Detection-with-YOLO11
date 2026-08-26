# 🧠 Brain Tumor Detection & Segmentation (YOLO11 + SAM2)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF.svg?style=for-the-badge&logo=ultralytics&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![SAM2](https://img.shields.io/badge/Meta%20AI-SAM%202-0081FB.svg?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/segment-anything-2)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-CC%20BY%204.0-green.svg?style=for-the-badge&logo=roboflow&logoColor=white)](https://universe.roboflow.com/brain-tumor-detection-wsera/tumor-detection-ko5jp/dataset/8)

An end-to-end medical imaging AI solution that combines the speed of **YOLO11** object detection with the pixel-level precision of **Meta's Segment Anything Model 2 (SAM2)** to localize, classify, and segment brain tumors from MRI scans. Includes a real-time **Streamlit Clinical Dashboard** for rapid diagnostic visualization and automated spatial reporting.

---

## 🎬 Live Demo & Video Showcase

> **Watch the full project video demonstration on LinkedIn:**  
> 🔗 **[Watch Demo Video on LinkedIn](https://www.linkedin.com/posts/ehtisham-ul-haq-83240a373_artificialintelligence-computervision-medicalai-activity-7433089066931412992-nBAZ?utm_source=social_share_send&utm_medium=member_desktop_web&rcm=ACoAAFxuaCYBNbjb5vpTAQPBe09ySxtAx33v-AA)**

---

## 🌟 Key Features

- **Multi-Class Tumor Detection**: High-confidence identification of **Glioma**, **Meningioma**, **Pituitary** tumors, and healthy (No Tumor) MRI slices.
- **Zero-Shot SAM2 Prompted Segmentation**: YOLO11 bounding box predictions serve as spatial prompts for SAM2 (`sam2_b.pt`), extracting accurate pixel-level anatomical masks of tumor margins.
- **Interactive Streamlit Dashboard**:
  - Instant MRI scan drag-and-drop analysis.
  - Interactive confidence threshold calibration slider (`0.0` – `1.0`).
  - Spatial tumor localization diagnostics (e.g., *Top-Right*, *Center-Middle*, *Bottom-Left*).
  - Clean side-by-side visual comparison between original scan and AI diagnostic report.
- **Reproducible Deep Learning Pipeline**: Complete Jupyter Notebook for custom dataset fine-tuning, metric evaluation, and multi-model inference.

---

## 📸 Visual Showcase & Results

### 1. YOLO11 Detection & Classification
The fine-tuned YOLO11 model identifies tumor lesions with high localization accuracy:

| **Meningioma Detection (98% Conf)** | **Pituitary Tumor Detection (96% Conf)** | **Glioma Detection (70% Conf)** |
| :---: | :---: | :---: |
| ![Meningioma Detection](screenshots/yolo11_detection_meningioma.jpg) | ![Pituitary Detection](screenshots/yolo11_detection_pituitary.jpg) | ![Glioma Detection](screenshots/yolo11_detection_glioma.jpg) |

### 2. SAM2 Pixel-Level Instance Segmentation
By feeding the YOLO11 bounding boxes into Segment Anything Model 2, the system extracts fine-grained anatomical masks:

| **Meningioma Instance Segmentation** | **Pituitary Instance Segmentation** |
| :---: | :---: |
| ![SAM2 Meningioma](screenshots/sam2_segmentation_meningioma.jpg) | ![SAM2 Pituitary](screenshots/sam2_segmentation_pituitary.jpg) |

### 3. Multi-Slice Batch Validation
Predictions across diverse MRI slices demonstrating robust generalization:

![Batch Validation Predictions](screenshots/validation_batch_predictions.jpg)

---

## 🔬 System Architecture & Inference Pipeline

The system operates via a decoupled, two-stage computer vision architecture:

```mermaid
flowchart TD
    A[MRI Scan Image Upload] --> B[Image Preprocessing & RGB Normalization]
    B --> C[Stage 1: YOLO11 Object Detection]
    C --> D{Tumor Detected?}
    D -- No --> E[Report: Healthy Tissue / No Tumor]
    D -- Yes --> F[Extract Bounding Box Coordinates & Class Label]
    F --> G[Compute Spatial Position Label Top/Middle/Bottom - Left/Center/Right]
    F --> H[Stage 2: SAM2 Prompt-Based Segmentation]
    H --> I[Generate Precise Pixel-Level Tumor Mask]
    G --> J[Streamlit Diagnostic Report Dashboard]
    I --> J
```

1. **Input Scan**: The user uploads an axial, coronal, or sagittal T1/T2 MRI image.
2. **Detection & Classification**: Custom YOLO11 identifies region-of-interest (ROI) candidate bounding boxes and assigns disease taxonomy.
3. **Prompt Generation**: Bounding box coordinates $[x_1, y_1, x_2, y_2]$ are formatted as spatial box prompts for SAM2.
4. **Instance Segmentation**: SAM2's mask decoder segments the boundary of the lesion within the ROI.
5. **Clinical Visualization**: Streamlit renders the detection overlay, tumor category, confidence score, and anatomical position.

---

## 📊 Model Performance & Evaluation

The YOLO11 model was trained for 25 epochs using stochastic gradient descent with momentum and cosine learning rate scheduling:

### Summary Metrics

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Precision (B)** | **88.1%** | Positive predictive value across detected tumor lesions |
| **mAP@50** | **66.9%** | Mean Average Precision at IoU threshold = 0.50 |
| **mAP@50-95** | **54.2%** | Mean Average Precision across IoU thresholds (0.50 to 0.95) |
| **Recall (B)** | **63.3%** | Sensitivity across all tumor categories |

### Performance Curves & Confusion Matrix

| **Training Loss & Metric Curves** | **Confusion Matrix** |
| :---: | :---: |
| ![Training Results](screenshots/training_metrics_results.png) | ![Confusion Matrix](screenshots/confusion_matrix.png) |

| **Precision-Recall (PR) Curve** | **F1-Score vs Confidence Curve** |
| :---: | :---: |
| ![PR Curve](screenshots/precision_recall_curve.png) | ![F1 Curve](screenshots/f1_confidence_curve.png) |

---

## 📁 Repository Structure

```text
├── app.py                         # Interactive Streamlit Web Application
├── brain_tumor_detection.ipynb    # End-to-end training & SAM2 inference notebook
├── my_tumor_model.pt              # Custom trained YOLO11 best model weights
├── yolo11n.pt                     # Base YOLO11 nano pre-trained weights
├── requirements.txt               # Project dependencies and libraries
├── .gitignore                     # Git ignore rules for caches, runs, and weights
├── test_images/                   # Sample MRI scans for testing
│   ├── glioma_3.jpg
│   ├── meningioma_3.jpg
│   ├── no_tumor_1.jpg
│   └── pituitary_5.jpg
├── screenshots/                   # Visual showcases, model predictions & metrics
│   ├── yolo11_detection_meningioma.jpg
│   ├── yolo11_detection_pituitary.jpg
│   ├── yolo11_detection_glioma.jpg
│   ├── sam2_segmentation_meningioma.jpg
│   ├── sam2_segmentation_pituitary.jpg
│   ├── training_metrics_results.png
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   ├── f1_confidence_curve.png
│   └── validation_batch_predictions.jpg
└── Tumor Detection/               # Dataset configuration & Roboflow splits
    ├── data.yaml                  # YOLO dataset configuration
    ├── README.dataset.txt
    └── README.roboflow.txt
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10, 3.11, or 3.12
- CUDA-compatible GPU (Optional, recommended for faster inference and training)

### 1. Clone the Repository
```bash
git clone https://github.com/ehtishamazing/Brain-Tumor-Detection-with-YOLO11.git
cd Brain-Tumor-Detection-with-YOLO11
```

### 2. Create and Activate Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Option A: Launch the Streamlit Web Dashboard
Run the interactive dashboard locally:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

1. Upload any MRI scan (`.jpg`, `.jpeg`, `.png`) from `test_images/` or your own data.
2. Adjust the **Confidence Threshold** slider in the sidebar as needed.
3. Click **"Analyze Image"** to view real-time localization, classification, and spatial report.

### Option B: Run the Jupyter Training & Inference Notebook
To experiment with SAM2 segmentation or retrain the YOLO11 model:
```bash
jupyter notebook brain_tumor_detection.ipynb
```
Follow the step-by-step cells for training, single-image detection, and SAM2 mask generation.

---

## 📦 Dataset Information

- **Dataset**: Brain Tumor Detection (Roboflow Universe)
- **License**: CC BY 4.0
- **Total Images**: 1,956 annotated MRI slices
- **Classes**:
  - `NO_tumor` (Healthy tissue)
  - `glioma` (Glioma tumor)
  - `meningioma` (Meningioma tumor)
  - `pituitary` (Pituitary tumor)
  - `space-occupying lesion`

---

## 🔮 Future Roadmap

- [ ] **3D Volumetric Segmentation**: Extend pipeline to support 3D MRI volumes in NIfTI (`.nii` / `.nii.gz`) and DICOM formats.
- [ ] **Multi-Modal Sequence Fusion**: Integrate T1, T2, and FLAIR sequence multi-channel inputs for enhanced diagnostic accuracy.
- [ ] **ONNX / TensorRT Export**: Quantize models to INT8/FP16 for ultra-low latency edge deployment in clinical workstations.
- [ ] **Report PDF Export**: Enable automatic export of medical diagnostic summaries into downloadable clinical PDF reports.

---

## 🤝 Contributing

Contributions, issues, and feature suggestions are welcome! Feel free to check the issues page or submit a pull request.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/FeatureName`)
3. Commit your Changes (`git commit -m 'Add FeatureName'`)
4. Push to the Branch (`git push origin feature/FeatureName`)
5. Open a Pull Request

---

## 📜 Acknowledgements & References

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) for real-time object detection.
- [Meta AI Segment Anything 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2) for zero-shot promptable segmentation.
- [Roboflow Universe](https://universe.roboflow.com/) for the annotated brain tumor MRI dataset.
- [Streamlit](https://streamlit.io/) for the web application framework.

---

## 👨‍💻 Author

**Ehtisham Ul Haq**  
- **LinkedIn**: [Ehtisham Ul Haq](https://www.linkedin.com/in/ehtisham-ul-haq-83240a373)  
- **Project Demo**: [LinkedIn Post & Video](https://www.linkedin.com/posts/ehtisham-ul-haq-83240a373_artificialintelligence-computervision-medicalai-activity-7433089066931412992-nBAZ)
