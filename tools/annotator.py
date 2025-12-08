import numpy as np
import matplotlib.pyplot as plt
import cv2
import json
import os
from src.vision import EndoVision
from PIL import Image

# ----------------- CONFIGURATION -----------------
# REMPLACER CECI par le chemin vers une image d'échographie que vous avez téléchargée.
# Ex: 'data/uterus_sample.jpg' (si vous la mettez dans le dossier data/)
IMAGE_PATH_FOR_ANNOTATION = 'data/sample.jpg' 
OUTPUT_FILE = 'data/annotations.json'
# -------------------------------------------------

def create_sample_image_if_not_exists():
    """Crée une image noire si l'utilisateur n'en a pas pour éviter l'erreur."""
    if not os.path.exists('data'):
        os.makedirs('data')
    if not os.path.exists(IMAGE_PATH_FOR_ANNOTATION):
        img_placeholder = np.zeros((256, 256), dtype=np.uint8)
        cv2.putText(img_placeholder, "PLACEZ IMAGE ICI", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        Image.fromarray(img_placeholder).save(IMAGE_PATH_FOR_ANNOTATION)
        print(f"ATTENTION: Image par défaut créée à {IMAGE_PATH_FOR_ANNOTATION}. Remplacez-la par une vraie image!")


def annoter_image_interactive(image_path):
    """
    Lance l'outil d'annotation pour définir le Bounding Box de l'endomètre.
    """
    if not os.path.exists(image_path):
        print(f"Erreur : Le fichier {image_path} est introuvable.")
        return

    # 1. Charger et Prétraiter l'image (via notre module Vision)
    image_pil = Image.open(image_path)
    vision_engine = EndoVision()
    # On utilise l'image nettoyée (CLAHE) car elle est plus facile à annoter
    image_traitee = vision_engine.pretraiter_image(image_pil) 

    print("\n--- OUTIL D'ANNOTATION LANCÉ ---")
    print("Veuillez cliquer SÉQUENTIELLEMENT sur les 4 coins du Bounding Box de l'endomètre.")
    print("Fermez la fenêtre Matplotlib une fois terminé.")
    
    # 2. Affichage interactif Matplotlib
    fig, ax = plt.subplots()
    # Matplotlib a besoin de RGB pour un affichage couleur, même si l'image est grise
    ax.imshow(image_traitee, cmap='gray') 
    ax.set_title(f"Annotation de: {os.path.basename(image_path)}")
    
    # ginput attend 4 clics de souris
    points = plt.ginput(n=4, timeout=30)
    
    plt.close(fig) # Fermer la fenêtre après la capture

    if len(points) == 4:
        # Convertir les coordonnées (flottants) en entiers
        points_entiers = [(int(x), int(y)) for x, y in points]
        
        # Coordonnées du Bounding Box (min/max x et y)
        x_coords = [p[0] for p in points_entiers]
        y_coords = [p[1] for p in points_entiers]

        bbox = {
            "xmin": min(x_coords),
            "ymin": min(y_coords),
            "xmax": max(x_coords),
            "ymax": max(y_coords)
        }
        
        # 3. Sauvegarde des annotations
        annotation = {
            "image_path": image_path,
            "bbox": bbox,
            "raw_points": points_entiers
        }
        
        # Charger les annotations existantes et ajouter la nouvelle
        if os.path.exists(OUTPUT_FILE):
            with open(OUTPUT_FILE, 'r') as f:
                data = json.load(f)
        else:
            data = []
            
        data.append(annotation)

        with open(OUTPUT_FILE, 'w') as f:
            json.dump(data, f, indent=4)
        
        print("\n✅ Annotation enregistrée avec succès!")
        print(f"Bounding Box: {bbox}")
    else:
        print("\n❌ Processus annulé ou moins de 4 points cliqués.")


if __name__ == '__main__':
    create_sample_image_if_not_exists()
    annoter_image_interactive(IMAGE_PATH_FOR_ANNOTATION)