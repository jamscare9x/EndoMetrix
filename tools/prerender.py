import cv2
import os
import numpy as np

def pretraitement_echographies(dossier_source, dossier_dest, taille_cible=(256, 256)):
    # Création du dossier de destination
    if not os.path.exists(dossier_dest):
        os.makedirs(dossier_dest)

    fichiers = [f for f in os.listdir(dossier_source) if f.startswith("patient_")]
    
    print(f"Début du traitement de {len(fichiers)} images...")

    for fichier in fichiers:
        chemin_img = os.path.join(dossier_source, fichier)
        
        # 1. Chargement en niveaux de gris (Grayscale)
        # Les échographies n'ont pas besoin de canaux RGB
        img = cv2.imread(chemin_img, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"Erreur de lecture : {fichier}")
            continue

        # 2. Redimensionnement (Resizing)
        # Indispensable pour que le tenseur d'entrée de l'IA soit constant
        img_resized = cv2.resize(img, taille_cible)

        # 3. Amélioration du contraste (CLAHE)
        # Contrast Limited Adaptive Histogram Equalization
        # Très efficace pour réduire le bruit spécifique aux ultrasons
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img_enhanced = clahe.apply(img_resized)

        # Sauvegarde
        chemin_sauvegarde = os.path.join(dossier_dest, fichier)
        cv2.imwrite(chemin_sauvegarde, img_enhanced)

    print("--- Prétraitement terminé ---")
    print(f"Images sauvegardées dans : {dossier_dest}")
    print(f"Format : {taille_cible}")

# --- Paramètres ---
# Dossier où sont vos images "patient_xxx.jpg"
input_folder = "../data/prerender_images" 
# Dossier pour les images prêtes pour l'IA
output_folder = "../data/dataset_ready_for_AI" 

# Exécution
pretraitement_echographies(input_folder, output_folder, taille_cible=(256, 256))