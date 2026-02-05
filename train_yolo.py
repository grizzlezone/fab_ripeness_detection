from ultralytics import YOLO
import os
import yaml

# Configuration
DATASET_DIR = os.path.abspath('dataset')
IMAGES_DIR = os.path.join(DATASET_DIR, 'images')
LABELS_DIR = os.path.join(DATASET_DIR, 'labels')
YAML_PATH = os.path.join(DATASET_DIR, 'dataset.yaml')

# Define classes
CLASSES = ['Unripe', 'Underripe', 'Ripe', 'Abnormal', 'Empty']

def create_dataset_yaml():
    data = {
        'path': DATASET_DIR,
        'train': 'images',  # assuming images are in dataset/images
        'val': 'images',    # using same for demo purposes (should be split)
        'names': {i: name for i, name in enumerate(CLASSES)}
    }
    
    with open(YAML_PATH, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Created {YAML_PATH}")

def train_yolo():
    # Ensure dataset.yaml exists
    create_dataset_yaml()
    
    # Check if labels exist
    if not os.path.exists(LABELS_DIR) or not os.listdir(LABELS_DIR):
        print("WARNING: 'dataset/labels' directory is empty or missing.")
        print("YOLO requires YOLO-format text files for training labels.")
        print("Please label your images (e.g., using LabelImg) before training.")
        print("For now, we will download a pre-trained model and attempt training (which will likely fail or warn without labels).")
    
    # Load a model
    model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

    # Train the model
    # epochs=100, imgsz=640
    print("Starting training...")
    try:
        results = model.train(data=YAML_PATH, epochs=50, imgsz=640, project='runs/yolo', name='palm_ripeness')
        print("Training complete.")
    except Exception as e:
        print(f"Training failed: {e}")
        print("Ensure you have labeled data in 'dataset/labels'.")

if __name__ == '__main__':
    train_yolo()
