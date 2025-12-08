import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from glob import glob



# Import de notre architecture
from unet_model import build_unet

# --- CONFIGURATION ---
IMG_H = 256
IMG_W = 256
BATCH_SIZE = 8       # Nombre d'images traitées en un coup (réduire si manque de RAM)
EPOCHS = 50          # Nombre de fois qu'on voit tout le dataset
LR = 1e-4            # Vitesse d'apprentissage (Learning Rate)
MODEL_PATH = "models/unet_endometre_final.h5"

# --- 1. MÉTRIQUES ET FONCTIONS DE COÛT (DICE) ---

def dice_coef(y_true, y_pred):
    """Calcule le score de chevauchement (1.0 = parfait, 0.0 = aucun chevauchement)"""
    y_true = tf.keras.backend.flatten(y_true)
    y_pred = tf.keras.backend.flatten(y_pred)
    smooth = 1e-5 # Pour éviter la division par zéro
    intersection = tf.keras.backend.sum(y_true * y_pred)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true) + tf.keras.backend.sum(y_pred) + smooth)

def dice_loss(y_true, y_pred):
    """L'erreur que le modèle doit minimiser"""
    return 1.0 - dice_coef(y_true, y_pred)

# --- 2. CHARGEMENT DES DONNÉES ---

def load_dataset(path_images, path_masks):
    """Charge les images et les masques depuis les dossiers"""
    images = sorted(glob(os.path.join(path_images, "*")))
    masks = sorted(glob(os.path.join(path_masks, "*")))
 
        # --- AJOUTEZ CES LIGNES POUR DÉBUGGER ---
    print(f"🔍 DEBUG : Images trouvées dans {path_images} : {len(images)}")
    print(f"🔍 DEBUG : Masques trouvés dans {path_masks} : {len(masks)}")
    # ----------------------------------------

    X = []
    Y = []
    
    print(f"Chargement de {len(images)} images...")
    
    for img_path, mask_path in zip(images, masks):
        # Lecture Image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_W, IMG_H))
        img = img / 255.0  # Normalisation entre 0 et 1
        img = np.expand_dims(img, axis=-1) # (256, 256, 1)
        
        # Lecture Masque
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_W, IMG_H))
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=-1)
        # Binarisation stricte (le masque doit être 0 ou 1)
        mask = (mask > 0.5).astype(np.float32)
        
        X.append(img)
        Y.append(mask)
        
    return np.array(X), np.array(Y)

# --- 3. BOUCLE D'ENTRAÎNEMENT ---

if __name__ == "__main__":
    # Création du dossier pour sauver le modèle
    if not os.path.exists("models"):
        os.makedirs("models")

    # A. Chargement
    # Assurez-vous d'avoir des images dans ces dossiers !
    data_x, data_y = load_dataset("data/raw_images", "data/masks")

    if len(data_x) < 2:
        print("⚠️ ERREUR: Pas assez de données. Utilisez le notebook d'annotation pour créer au moins 2 paires.")
        exit()

    # B. Séparation Train / Validation (80% / 20%)
    train_x, val_x, train_y, val_y = train_test_split(data_x, data_y, test_size=0.2, random_state=42)
    print(f"Train size: {len(train_x)} - Val size: {len(val_x)}")

    # C. Construction du modèle
    model = build_unet((IMG_H, IMG_W, 1))
    
    # Compilation avec l'optimiseur Adam et notre Dice Loss
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), 
                  loss=dice_loss, 
                  metrics=[dice_coef])

    # D. Callbacks (Outils de contrôle)
    callbacks = [
        # Sauvegarde seulement si le modèle s'améliore
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, verbose=1, save_best_only=True),
        # Réduit la vitesse d'apprentissage si on stagne
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, verbose=1),
        # Arrête tout si on ne progresse plus (évite de surchauffer pour rien)
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]

    # E. START ENGINE
    print("\n🚀 Démarrage de l'entraînement...")
    history = model.fit(
        train_x, train_y,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(val_x, val_y),
        callbacks=callbacks
    )
    
    print("\n✅ Entraînement terminé. Modèle sauvegardé dans :", MODEL_PATH)