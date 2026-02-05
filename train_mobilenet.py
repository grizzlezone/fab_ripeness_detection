import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Configuration
DATASET_DIR = 'dataset'
IMAGES_DIR = os.path.join(DATASET_DIR, 'images')
METADATA_FILE = os.path.join(DATASET_DIR, 'metadata.csv')
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
CLASSES = ['Unripe', 'Underripe', 'Ripe', 'Abnormal', 'Empty']

def load_data():
    if not os.path.exists(METADATA_FILE):
        print("Metadata file not found. Run extract_frames.py first.")
        return None, None
        
    df = pd.read_csv(METADATA_FILE)
    
    # Create target columns (Binary: Present or Not)
    # Alternatively, we could do regression on the counts.
    # Here we define "Present" if count > 0
    targets = []
    image_paths = []
    
    for idx, row in df.iterrows():
        img_path = os.path.join(IMAGES_DIR, row['image_name'])
        if os.path.exists(img_path):
            image_paths.append(img_path)
            # Vector: [1, 0, 1, 0, 0]
            label = [1 if row[c] > 0 else 0 for c in CLASSES]
            targets.append(label)
            
    return np.array(image_paths), np.array(targets)

class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_paths, labels, batch_size=32, dim=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.dim = dim
        self.on_epoch_end()
        
    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))
        
    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        image_paths_temp = [self.image_paths[k] for k in indexes]
        y = self.labels[indexes]
        
        X = self.__data_generation(image_paths_temp)
        return X, y
        
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.image_paths))
        np.random.shuffle(self.indexes)
        
    def __data_generation(self, image_paths_temp):
        X = np.empty((self.batch_size, *self.dim, 3))
        
        for i, path in enumerate(image_paths_temp):
            img = load_img(path, target_size=self.dim)
            x = img_to_array(img)
            X[i,] = x / 255.0  # Normalize
            
        return X

def build_model():
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    # Multi-label classification: Sigmoid activation
    predictions = Dense(len(CLASSES), activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
        
    model.compile(optimizer=Adam(learning_rate=0.0001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    return model

def train_mobilenet():
    print("Loading data...")
    image_paths, targets = load_data()
    if image_paths is None or len(image_paths) == 0:
        print("No data found.")
        return

    print(f"Loaded {len(image_paths)} images.")
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(image_paths, targets, test_size=0.2, random_state=42)
    
    train_gen = DataGenerator(X_train, y_train, batch_size=BATCH_SIZE, dim=IMG_SIZE)
    val_gen = DataGenerator(X_val, y_val, batch_size=BATCH_SIZE, dim=IMG_SIZE)
    
    print("Building model...")
    model = build_model()
    model.summary()
    
    print("Starting training...")
    model.fit(train_gen, 
              validation_data=val_gen,
              epochs=EPOCHS)
              
    model.save('dataset/mobilenetv2_palm.h5')
    print("Model saved to dataset/mobilenetv2_palm.h5")

if __name__ == "__main__":
    train_mobilenet()
