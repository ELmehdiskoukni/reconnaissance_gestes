import cv2
import numpy as np
import os
import pickle
from collections import deque
from tensorflow.keras.models import load_model

# --- Configuration ---
MODEL_TO_USE = 'cnn_lstm' # Choisissez 'cnn' ou 'cnn_lstm'
MODEL_DIR = 'models'
PROCESSED_DATA_DIR = 'processed_data'
IMG_SIZE = 64 # Taille de l'image d'entrée du modèle

# --- Configuration de la Webcam (identique à la collecte de données) ---
WEBCAM_WIDTH = 1280
WEBCAM_HEIGHT = 720
ROI_SIZE = 300       # Taille de la zone de capture (carré)

# Charger le label encoder
with open(os.path.join(PROCESSED_DATA_DIR, 'label_encoder.pkl'), 'rb') as f:
    label_encoder = pickle.load(f)
class_names = label_encoder.classes_

# Charger le modèle approprié
if MODEL_TO_USE == 'cnn':
    model_path = os.path.join(MODEL_DIR, 'mon_cnn.h5') # ou .keras si vous avez modifié
    model = load_model(model_path)
    print("Modèle CNN chargé.")
elif MODEL_TO_USE == 'cnn_lstm':
    model_path = os.path.join(MODEL_DIR, 'mon_cnn_lstm.h5') # ou .h5
    model = load_model(model_path)
    print("Modèle CNN+LSTM chargé.")
    # Initialiser la file d'attente pour les séquences
    SEQ_LENGTH = 15 # Doit correspondre à la valeur utilisée pour l'entraînement
    sequence_buffer = deque(maxlen=SEQ_LENGTH)
else:
    raise ValueError("MODEL_TO_USE doit être 'cnn' ou 'cnn_lstm'")

# Initialiser la webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam.")
    exit()

# Définir la résolution de la webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

# Récupérer la résolution réelle
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Résolution de la webcam : {frame_width}x{frame_height}")

# Calculer les coordonnées de la ROI pour qu'elle soit centrée (identique à la collecte)
roi_w, roi_h = ROI_SIZE, ROI_SIZE
roi_x = (frame_width - roi_w) // 2
roi_y = (frame_height - roi_h) // 2

# Créer une fenêtre redimensionnable
cv2.namedWindow('Real-time Gesture Recognition', cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Retourner l'image horizontalement (effet miroir)
    frame = cv2.flip(frame, 1)
    
    # Dessiner la région d'intérêt (ROI)
    cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)
    
    # Extraire et prétraiter la ROI
    roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_resized = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE))
    roi_normalized = roi_resized / 255.0
    roi_expanded = np.expand_dims(roi_normalized, axis=-1) # (64, 64, 1)

    prediction_label = "En attente..."

    if MODEL_TO_USE == 'cnn':
        # Préparer pour le CNN (batch de 1)
        input_data = np.expand_dims(roi_expanded, axis=0) # (1, 64, 64, 1)
        prediction = model.predict(input_data)
        index = np.argmax(prediction)
        prediction_label = class_names[index]
    
    elif MODEL_TO_USE == 'cnn_lstm':
        # Ajouter l'image à la file d'attente
        sequence_buffer.append(roi_expanded)
        
        # Faire une prédiction seulement si la file est pleine
        if len(sequence_buffer) == SEQ_LENGTH:
            input_sequence = np.array(sequence_buffer)
            input_sequence = np.expand_dims(input_sequence, axis=0) # (1, 15, 64, 64, 1)
            prediction = model.predict(input_sequence)
            index = np.argmax(prediction)
            prediction_label = class_names[index]

    # Afficher la prédiction
    cv2.putText(frame, f"Prediction: {prediction_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Real-time Gesture Recognition', frame)
    
    # Quitter avec la touche 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()