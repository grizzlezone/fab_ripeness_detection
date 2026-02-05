import os
import cv2
import re
import pandas as pd
import glob
from tqdm import tqdm

# Configuration
SOURCE_DIR = 'raw-ffb-plantation'
OUTPUT_DIR = 'dataset'
IMAGES_DIR = os.path.join(OUTPUT_DIR, 'images')
METADATA_FILE = os.path.join(OUTPUT_DIR, 'metadata.csv')
FRAME_INTERVAL = 30  # Extract 1 frame every 30 frames (approx 1 per second)

# Class mappings
# Mentah -> Unripe
# Kurang Masak -> Underripe
# Masak -> Ripe
# Abnormal -> Abnormal
# Bunga -> Empty
CLASSES = ['Unripe', 'Underripe', 'Ripe', 'Abnormal', 'Empty']

def parse_filename(filename):
    """
    Parses the filename to extract counts of each class.
    Example: "Mentah 3 kurang masak 1 abnormal 1 .mp4"
    """
    name = os.path.basename(filename).lower()
    name = name.replace('.mp4', '')
    
    counts = {k: 0 for k in CLASSES}
    
    # Normalize string to make parsing easier
    # Replace 'kurang masak' with a unique token to avoid conflict with 'masak'
    name = name.replace('kurang masak', 'underripe')
    name = name.replace('mentah', 'unripe')
    name = name.replace('masak', 'ripe')
    name = name.replace('abnormal', 'abnormal')
    name = name.replace('bunga', 'empty')
    
    # Regex to find patterns like "word number"
    # We look for the class name followed by a number
    for cls in CLASSES:
        cls_lower = cls.lower()
        # Pattern: class name followed by optional space/punctuation and then a digit
        pattern = f"{cls_lower}[^0-9]*([0-9]+)"
        match = re.search(pattern, name)
        if match:
            try:
                counts[cls] = int(match.group(1))
            except ValueError:
                pass
                
    return counts

def extract_frames():
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
        
    video_files = glob.glob(os.path.join(SOURCE_DIR, '**', '*.mp4'), recursive=True)
    
    metadata_list = []
    
    print(f"Found {len(video_files)} video files.")
    
    for video_path in tqdm(video_files):
        video_name = os.path.basename(video_path)
        file_id = os.path.splitext(video_name)[0]
        
        # Parse counts
        counts = parse_filename(video_name)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            continue
            
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % FRAME_INTERVAL == 0:
                image_name = f"{file_id}_frame_{frame_count}.jpg"
                image_path = os.path.join(IMAGES_DIR, image_name)
                
                cv2.imwrite(image_path, frame)
                
                # Add to metadata
                row = {'image_name': image_name, 'original_video': video_name}
                row.update(counts)
                metadata_list.append(row)
                saved_count += 1
                
            frame_count += 1
            
        cap.release()
        
    # Save metadata
    df = pd.DataFrame(metadata_list)
    df.to_csv(METADATA_FILE, index=False)
    print(f"Extraction complete. {len(df)} frames extracted.")
    print(f"Metadata saved to {METADATA_FILE}")

if __name__ == "__main__":
    extract_frames()
