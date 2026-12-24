# Waste Classification

A real-time waste detection and classification desktop application built with YOLOv8n as part of a university course project.

## Features

- Real-time object detection using a camera
- Image upload and analysis
- Six waste categories: plastic, glass, metal, paper, cardboard, and general waste
- Bounding boxes and confidence scores
- Turkish user interface
- CPU and NVIDIA GPU support

## Technologies

- Python
- YOLOv8n (Ultralytics)
- PyTorch
- OpenCV
- PySide6

## Model Training

The YOLOv8n model was fine-tuned using transfer learning. Training data was collected from TrashNet, Drinking Waste, TACO, and additional image sources.

| Parameter | Value |
|---|---:|
| Training images | 3,461 |
| Validation images | 357 |
| Epochs | 83 |
| Best epoch | 68 |
| Batch size | 8 |
| Image size | 640 × 640 |
| Optimizer | AdamW |
| GPU | NVIDIA RTX 3060 |

## Model Performance

| Metric | Result |
|---|---:|
| Precision | 86.20% |
| Recall | 86.57% |
| mAP50 | 91.76% |
| mAP50–95 | 83.40% |

Results are based on the validation dataset. Performance may vary depending on lighting, background complexity, and object visibility.

## Installation

Python 3.12 is recommended.

```powershell
git clone https://github.com/BurakEmrekocabicak/waste-classification.git
cd waste-classification
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
