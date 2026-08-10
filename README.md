# Roboflow Parking Lot Availability Detection

This repository contains a lightweight, stand-alone Python implementation for detecting occupied and empty parking spaces in parking lots using the Roboflow Inference API, supplemented by a multi-stage post-processing refinement pipeline.

## Features

- **Roboflow Inference API Integration**: Detects parking spots (`Car` vs. `Empty`) using a pre-trained model.
- **Smart Refinement Pipeline**: A custom heuristic filter to drastically reduce false-positive "Empty" space detections. The refinement pipeline processes raw predictions through five stages:
  1. **Edge-Margin Exclusion**: Removes detections close to image borders.
  2. **Car-Anchored Size & Aspect Ratio Filter**: Calibrates the expected size/ratio of parking slots using the median size of detected cars.
  3. **Parking-Row Y-Alignment**: Ensures empty slots share a horizontal band/row with actual cars.
  4. **Proximity Filter**: Filters out remote detections that are isolated from other cars.
  5. **Surface Color Filter**: Excludes detections on grass, dirt, or shadows by analyzing ROI color profiles in the HSV color space.
- **Annotated Visualizations**: Automatically draws color-coded bounding boxes around spaces (Green = Empty, Red = Car/Occupied) with confidence metrics.

---

## Setup & Installation

### 1. Prerequisites
- Python 3.8 or higher.
- A Roboflow Account (to obtain an API key).

### 2. Install Dependencies
Install the required packages using `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in the root directory (copied from `.env.example`):
```bash
ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
```

---

## How to Run

### Run Smart Detection (Refinement Pipeline)
To run the full detection pipeline with false-positive refinement:
```bash
python run_roboflow.py --image test_image.jpg --output roboflow_output_boxes.jpg --confidence 0.55 --iou 0.40
```

#### Parameters:
- `--image`: Path to the input image (defaults to `test_image.jpg`).
- `--output`: Path to save the annotated output image (defaults to `roboflow_output_boxes.jpg`).
- `--confidence`: Confidence threshold filter (defaults to `0.55`).
- `--iou`: Intersection over Union (IoU) threshold for Non-Maximum Suppression (defaults to `0.40`).

### Run Raw Inference (No Refinement)
To run raw, basic inference on the model:
```bash
python roboflow_inference.py
```
*(Make sure to edit `roboflow_inference.py` to add your workspace and project details if running custom models.)*
