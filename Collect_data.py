import cv2
import os
import numpy as np

# --- Configuration ---
DATA_DIR = 'dataset'
GESTURES = ['paume_ouverte', 'poing_ferme', 'victoire', 'ok']
IMG_SIZE = 64 # Taille de l'image sauvegardée
NUM_IMAGES_PER_GESTURE = 100

# --- Configuration de la Webcam ---
WEBCAM_WIDTH = 1280  # Essayez 1920 pour du Full HD si votre webcam le supporte
WEBCAM_HEIGHT = 720  # Essayez 1080 pour du Full HD
ROI_SIZE = 300       # Taille de la zone de capture (carré)

# Créer les dossiers s'ils n'existent pas
for gesture in GESTURES:
    path = os.path.join(DATA_DIR, gesture)
    if not os.path.exists(path):
        os.makedirs(path)

# Initialiser la webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam.")
    exit()

# Définir la résolution de la webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

# Récupérer la résolution réelle (au cas où la webcam ne supporte pas celle demandée)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Résolution de la webcam : {frame_width}x{frame_height}")

# Calculer les coordonnées de la ROI pour qu'elle soit centrée
roi_w, roi_h = ROI_SIZE, ROI_SIZE
roi_x = (frame_width - roi_w) // 2
roi_y = (frame_height - roi_h) // 2

# Créer une fenêtre redimensionnable
cv2.namedWindow('Data Collection', cv2.WINDOW_NORMAL)

# Boucle de capture pour chaque geste
for gesture in GESTURES:
    count = 0
    print(f"--- Prêt à capturer pour le geste : '{gesture}' ---")
    print(f"Placez votre main dans le cadre et appuyez sur 'ESPACE' pour capturer ({NUM_IMAGES_PER_GESTURE} images).")
    print("Appuyez sur 'q' pour passer au geste suivant.")
    
    while count < NUM_IMAGES_PER_GESTURE:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Retourner l'image horizontalement (effet miroir)
        frame = cv2.flip(frame, 1)
        
        # Dessiner la région d'intérêt (ROI)
        cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)
        
        # Afficher les instructions
        cv2.putText(frame, f"Gesture: {gesture} ({count}/{NUM_IMAGES_PER_GESTURE})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow('Data Collection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):
            # Extraire la ROI, la redimensionner et sauvegarder
            roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_resized = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE))
            
            img_path = os.path.join(DATA_DIR, gesture, f"{gesture}_{count}.png")
            cv2.imwrite(img_path, roi_resized)
            print(f"Image sauvegardée : {img_path}")
            count += 1
        
        if key == ord('q'):
            break # Passer au geste suivant

cap.release()
cv2.destroyAllWindows()
print("Collecte de données terminée.")