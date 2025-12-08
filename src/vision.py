import cv2
import numpy as np
import os
from PIL import Image

# Import TensorFlow / Keras robuste
import tensorflow as tf
try:
    from tensorflow.keras.models import load_model
except ImportError:
    from keras.models import load_model

class EndoVision:
    def __init__(self):
        self.model_path = "models/unet_endometre_final.h5"
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            if os.path.exists(self.model_path):
                self.model = load_model(self.model_path, compile=False)
                print("✅ Modèle IA chargé !")
            else:
                print(f"⚠️ Modèle introuvable : {self.model_path}")
        except Exception as e:
            print(f"⚠️ Erreur chargement : {e}")

    def pretraiter_image(self, image_pil):
        img_np = np.array(image_pil)
        if len(img_np.shape) == 3:
            img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_np

        img_resized = cv2.resize(img_gray, (256, 256))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_clahe = clahe.apply(img_resized)
        return img_clahe

    def calculer_epaisseur_max(self, mask):
        if np.all(mask == 0): return 0.0
        if np.count_nonzero(mask == 255) == mask.size: return 99.9

        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        max_val = np.max(dist)
        
        if not np.isfinite(max_val): return 99.9
        if max_val == 0: return 0.0

        return 2 * np.max(dist)

    def predire_epaisseur(self, image_pil):
        # 1. Prétraitement
        img_input = self.pretraiter_image(image_pil)
        x = img_input / 255.0
        x = np.expand_dims(x, axis=0)
        x = np.expand_dims(x, axis=-1)

        thickness_mm = 0.0
        pred_mask = None

        if self.model:
            try:
                # Prédiction brute (Probabilités entre 0.0 et 1.0)
                raw_pred = self.model.predict(x, verbose=0)[0] 
                
                # --- MODIFICATION CRITIQUE ---
                # On baisse le seuil de 0.5 à 0.1 (10% de confiance suffit)
                # Cela force l'IA à être moins timide
                SEUIL_CONFIANCE = 0.10 
                
                pred_mask = (raw_pred > SEUIL_CONFIANCE).astype(np.uint8) * 255
                pred_mask = pred_mask.reshape(256, 256)
                
                # Petit nettoyage morphologique (boucher les trous)
                kernel = np.ones((3,3), np.uint8)
                pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)
                
                # Calcul épaisseur (en pixels pour l'instant)
                thickness_px = self.calculer_epaisseur_max(pred_mask)
                thickness_mm = thickness_px * 0.05 # Valeur brute avant calibration app.py
                
            except Exception as e:
                print(f"Erreur prédiction : {e}")
                return 0.0, None
        else:
            # Simulation
            return 8.0, np.zeros((256, 256), dtype=np.uint8)

        return round(thickness_mm, 2), pred_mask