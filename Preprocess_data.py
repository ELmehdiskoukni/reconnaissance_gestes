import cv2
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import pickle

# --- Configuration ---
DATA_DIR = 'dataset'
PROCESSED_DATA_DIR = 'processed_data'
IMG_SIZE = 64

# Créer le dossier pour les données traitées
if not os.path.exists(PROCESSED_DATA_DIR):
    os.makedirs(PROCESSED_DATA_DIR)

# Charger les images et les étiquettes
data = []
labels = []
gestures = sorted(os.listdir(DATA_DIR))

for gesture in gestures:
    gesture_path = os.path.join(DATA_DIR, gesture)
    for img_name in os.listdir(gesture_path):
        img_path = os.path.join(gesture_path, img_name)
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img)
            labels.append(gesture)
        except Exception as e:
            print(f"Erreur lors du chargement de l'image {img_path}: {e}")

# Prétraitement des données
data = np.array(data, dtype="float32") / 255.0
data = np.expand_dims(data, axis=-1) # Ajouter une dimension pour le canal de couleur

# Encoder les étiquettes
label_encoder = LabelEncoder()
labels_int = label_encoder.fit_transform(labels)
labels_categorical = to_categorical(labels_int)

# Sauvegarder le label encoder
with open(os.path.join(PROCESSED_DATA_DIR, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

# Diviser les données en ensembles d'entraînement et de validation
(X_train, X_val, y_train, y_val) = train_test_split(data, labels_categorical, test_size=0.2, random_state=42, stratify=labels_categorical)

# Sauvegarder les données traitées
np.save(os.path.join(PROCESSED_DATA_DIR, 'X_train.npy'), X_train)
np.save(os.path.join(PROCESSED_DATA_DIR, 'y_train.npy'), y_train)
np.save(os.path.join(PROCESSED_DATA_DIR, 'X_val.npy'), X_val)
np.save(os.path.join(PROCESSED_DATA_DIR, 'y_val.npy'), y_val)

print("Prétraitement terminé. Données sauvegardées dans le dossier 'processed_data'.")