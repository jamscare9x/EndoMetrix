import cv2
import numpy as np
from PIL import Image

class EndoVision:
    def __init__(self):
        # Ici, nous chargerons plus tard le modèle U-Net
        pass

    def pretraiter_image(self, image_pil):
        """
        Transforme l'image brute en une image prête pour l'IA.
        Retourne : L'image nettoyée (numpy array)
        """
        # 1. Conversion PIL vers OpenCV (RGB -> BGR -> Gris)
        img_np = np.array(image_pil)
        
        # Si l'image a 3 canaux (couleur), on passe en gris
        if len(img_np.shape) == 3:
            img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_np

        # 2. Redimensionnement (Standardisation pour l'IA)
        # On fixe une taille standard, ex: 256x256 pixels
        img_resized = cv2.resize(img_gray, (256, 256))

        # 3. Réduction du Bruit (Gaussian Blur)
        # Lisse l'image pour atténuer le "grain" de l'échographie
        img_blurred = cv2.GaussianBlur(img_resized, (5, 5), 0)

        # 4. Amélioration du Contraste (CLAHE)
        # Contrast Limited Adaptive Histogram Equalization
        # C'est magique pour le médical : ça augmente le contraste localement
        # sans amplifier le bruit dans les zones unies.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_clahe = clahe.apply(img_blurred)

        return img_clahe

    def predire_epaisseur(self, image_pil):
        """
        Pipeline complet : Prétraitement -> Prédiction
        """
        # A. On nettoie l'image
        img_clean = self.pretraiter_image(image_pil)
        
        # B. (Futur) On passera img_clean dans le réseau de neurones U-Net
        # Pour l'instant, on simule encore la mesure finale
        # Mais on va retourner l'image nettoyée pour l'afficher à l'utilisateur !
        
        simulation_mesure = np.random.uniform(4.0, 12.0)
        
        return round(simulation_mesure, 2), img_clean