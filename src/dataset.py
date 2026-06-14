import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# Define standard categories in order
CATEGORIES = [
    '01_palm',
    '02_fist',
    '03_thumbs-up',
    '04_thumbs-down',
    '05_index-right',
    '06_index-left',
    '07_no-gesture'
]

# Simple mapping of folder name to readable label
LABEL_NAMES = {
    '01_palm': 'Palm',
    '02_fist': 'Fist',
    '03_thumbs-up': 'Thumbs Up',
    '04_thumbs-down': 'Thumbs Down',
    '05_index-right': 'Index Right',
    '06_index-left': 'Index Left',
    '07_no-gesture': 'No Gesture'
}

def load_dataset(data_dir='data', img_size=(120, 120)):
    """
    Loads images from the data directory, resizes them, normalizes pixel values,
    and returns features (X) and labels (y).
    """
    X = []
    y = []
    
    # Map folder names to integer labels
    category_to_idx = {cat: idx for idx, cat in enumerate(CATEGORIES)}
    
    for category in CATEGORIES:
        cat_dir = os.path.join(data_dir, category)
        if not os.path.exists(cat_dir):
            continue
            
        idx = category_to_idx[category]
        files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for file in files:
            img_path = os.path.join(cat_dir, file)
            try:
                # Open image, convert to grayscale, and resize
                with Image.open(img_path) as img:
                    img = img.convert('L')
                    if img.size != img_size:
                        img = img.resize(img_size, Image.Resampling.LANCZOS)
                    
                    # Convert to numpy array and normalize
                    img_arr = np.array(img, dtype=np.float32) / 255.0
                    X.append(img_arr.flatten())
                    y.append(idx)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    return X, y, CATEGORIES, LABEL_NAMES

def get_train_test_splits(data_dir='data', img_size=(120, 120), test_size=0.2, random_state=42):
    """
    Loads the dataset and returns train/test splits.
    """
    X, y, categories, label_names = load_dataset(data_dir, img_size)
    
    # Stratified split to preserve class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, categories, label_names
