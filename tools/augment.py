import cv2
import numpy as np
import os
import random

def ajouter_bruit_gaussien(image):
    row, col = image.shape
    mean = 0
    var = 10
    sigma = var**0.5
    gauss = np.random.normal(mean, sigma, (row, col))
    gauss = gauss.reshape(row, col)
    noisy = image + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def augmentation_donnees(dossier_source, dossier_dest, nb_variantes=5):
    if not os.path.exists(dossier_dest):
        os.makedirs(dossier_dest)

    fichiers = [f for f in os.listdir(dossier_source) if f.startswith("patient_") and f.endswith(".jpg")]
    
    print(f"Génération de données : {len(fichiers)} images sources x {nb_variantes} variantes.")

    for fichier in fichiers:
        img_path = os.path.join(dossier_source, fichier)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None: continue

        # On garde l'image originale dans le nouveau dossier aussi
        cv2.imwrite(os.path.join(dossier_dest, fichier), img)

        nom_base = os.path.splitext(fichier)[0] # ex: patient_010

        for i in range(1, nb_variantes + 1):
            img_aug = img.copy()
            rows, cols = img_aug.shape

            # --- 1. Rotation aléatoire (-10 à +10 degrés) ---
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
            # BORDER_REFLECT remplit les bords noirs avec l'image miroir (meilleur pour l'IA)
            img_aug = cv2.warpAffine(img_aug, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)

            # --- 2. Zoom léger (Crop & Resize) ---
            # On zoome parfois (50% de chance)
            if random.random() > 0.5:
                zoom_factor = random.uniform(0.85, 0.95) # Zoom entre 5% et 15%
                crop_h, crop_w = int(rows * zoom_factor), int(cols * zoom_factor)
                start_h = (rows - crop_h) // 2
                start_w = (cols - crop_w) // 2
                # On recadre au centre
                img_aug = img_aug[start_h:start_h+crop_h, start_w:start_w+crop_w]
                # On remet à la taille originale
                img_aug = cv2.resize(img_aug, (cols, rows))

            # --- 3. Miroir Horizontal (Flip) ---
            # 50% de chance de retourner l'image horizontalement
            if random.random() > 0.5:
                img_aug = cv2.flip(img_aug, 1)

            # --- 4. Variation de luminosité ---
            value = random.randint(-30, 30)
            img_aug = cv2.add(img_aug, value) # Ajoute ou retire de la luminosité

            # --- 5. Ajout de bruit (optionnel, parfois) ---
            if random.random() > 0.7:
                img_aug = ajouter_bruit_gaussien(img_aug)

            # Sauvegarde : patient_010_v1.jpg, patient_010_v2.jpg...
            nouveau_nom = f"{nom_base}_v{i}.jpg"
            cv2.imwrite(os.path.join(dossier_dest, nouveau_nom), img_aug)

    print(f"--- Terminé ---")
    print(f"Total théorique d'images : {len(fichiers) * (nb_variantes + 1)}")

# --- Paramètres ---
# Utilisez le dossier des images déjà redimensionnées/traitées
input_ready = "../data/dataset_ready_for_AI"
output_aug = "../data/dataset_augmented"

augmentation_donnees(input_ready, output_aug, nb_variantes=9) 
# nb_variantes=9 + l'originale = 10 images par patient. 
# 100 patients * 10 = 1000 images au total.