import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout
import numpy as np
import os
import matplotlib.pyplot as plt

# --- Configuration ---
PROCESSED_DATA_DIR = 'processed_data'
MODEL_DIR = 'models'
IMG_SIZE = 64
SEQ_LENGTH = 15 # Nombre d'images par séquence
NUM_CLASSES = 4
EPOCHS = 30
BATCH_SIZE = 32

# Créer le dossier pour les modèles
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# Charger les données prétraitées
X_train_flat = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_train.npy'))
y_train_flat = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_train.npy'))
X_val_flat = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_val.npy'))
y_val_flat = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_val.npy'))

# Fonction pour créer des séquences
def create_sequences(data, labels, seq_length):
    sequences = []
    seq_labels = []
    for i in range(len(data) - seq_length + 1):
        sequences.append(data[i:i+seq_length])
        # L'étiquette de la séquence est l'étiquette de la dernière image
        seq_labels.append(labels[i+seq_length-1])
    return np.array(sequences), np.array(seq_labels)

# Créer les séquences d'entraînement et de validation
X_train_seq, y_train_seq = create_sequences(X_train_flat, y_train_flat, SEQ_LENGTH)
X_val_seq, y_val_seq = create_sequences(X_val_flat, y_val_flat, SEQ_LENGTH)

print(f"Forme des séquences d'entraînement : {X_train_seq.shape}")
print(f"Forme des séquences de validation : {X_val_seq.shape}")

# Définir l'architecture du modèle CNN+LSTM
model = Sequential([
    TimeDistributed(Conv2D(32, (3, 3), activation='relu'), input_shape=(SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1)),
    TimeDistributed(MaxPooling2D((2, 2))),
    TimeDistributed(Conv2D(64, (3, 3), activation='relu')),
    TimeDistributed(MaxPooling2D((2, 2))),
    TimeDistributed(Flatten()),
    LSTM(64, return_sequences=False),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

# Compiler le modèle
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Entraîner le modèle
history = model.fit(X_train_seq, y_train_seq,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(X_val_seq, y_val_seq))

# Sauvegarder le modèle
model.save(os.path.join(MODEL_DIR, 'mon_cnn_lstm.h5'))
print("Modèle CNN+LSTM sauvegardé.")

# Afficher les courbes d'entraînement 

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.legend()
plt.show()