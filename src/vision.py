import numpy as np

# Plus tard, nous importerons TensorFlow ou PyTorch ici
# import tensorflow as tf

class EndoVision:
    def __init__(self):
        self.model_path = "models/unet_segmentation.h5"
        self.is_loaded = False

    def charger_modele(self):
        """
        Chargera les poids du réseau de neurones
        """
        print("Chargement du modèle IA... (Simulation)")
        self.is_loaded = True
        return True

    def predire_epaisseur(self, image_path):
        """
        Prend une image en entrée, et retourne une épaisseur en mm
        """
        if not self.is_loaded:
            self.charger_modele()
        
        # TODO: Implémenter le prétraitement de l'image (OpenCV)
        # TODO: Implémenter la prédiction du modèle
        
        print(f"Analyse de l'image : {image_path}")
        
        # Pour l'instant, on retourne une valeur aléatoire pour tester l'interface
        valeur_simulee = np.random.uniform(4.0, 12.0)
        return round(valeur_simulee, 2)