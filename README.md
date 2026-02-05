# Palm Ripeness Detection

This project implements a pipeline for detecting and classifying fresh fruit bunches (FFB) in palm plantations using **YOLO** (for object detection) and **MobileNetV2** (for classification).

## Dataset
The project uses the `raw-ffb-plantation` dataset, which consists of video files.
The filenames contain weak labels indicating the count of fruits in different ripeness categories:
- **Mentah** (Unripe)
- **Kurang Masak** (Underripe)
- **Masak** (Ripe)
- **Abnormal**
- **Bunga** (Empty/Flower)

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Preparation
Extract frames from the raw videos. This script also parses the filenames to create a `metadata.csv` file with class counts.

```bash
python extract_frames.py
```
*Note: This will create a `dataset/images` folder and `dataset/metadata.csv`.*

### 2. YOLO Training (Object Detection)
YOLO requires bounding box annotations.
1. Run `python extract_frames.py` to get images.
2. Use a tool like **LabelImg** or **CVAT** to label the images in `dataset/images`.
3. Save labels to `dataset/labels` (YOLO format).
4. Train the model:
   ```bash
   python train_yolo.py
   ```

### 3. MobileNetV2 Training (Classification)
This script trains a Multi-Label Classifier using the weak labels extracted from filenames (presence of fruit types in the frame).

```bash
python train_mobilenet.py
```

## Project Structure
- `extract_frames.py`: Converts videos to images and parses metadata.
- `train_yolo.py`: Setup for YOLOv8 training.
- `train_mobilenet.py`: Training script for MobileNetV2.
- `dataset/`: Generated folder containing images and metadata.
