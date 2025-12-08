import os

def renamer_images(dossier_source, dossier_destination):
    # Créer le dossier de destination s'il n'existe pas
    if not os.path.exists(dossier_destination):
        os.makedirs(dossier_destination)

    # Récupérer les fichiers du dossier source (filtre jpg/png)
    fichiers = [f for f in os.listdir(dossier_source) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    fichiers.sort() # On trie pour avoir un ordre constant

    # Vérifier qu'il y a assez d'images
    if len(fichiers) < 150:
        print(f"Attention : Seulement {len(fichiers)} images trouvées. Il en faut 200.")
        return

    # Compteur de départ demandé : 0
    compteur = 0 

    # Boucle pour traiter exactement 100 images
    for i in range(len(fichiers)):
        ancien_nom = fichiers[i]
        extension = os.path.splitext(ancien_nom)[1] # Garde l'extension originale (.jpg)
        
        # Formatage du nouveau nom : patient_XXX
        nouveau_nom = f"patient_{compteur:03d}{extension}"
        
        chemin_ancien = os.path.join(dossier_source, ancien_nom)
        chemin_nouveau = os.path.join(dossier_destination, nouveau_nom)

        # Copie et renommage (ici on utilise os.rename pour déplacer/renommer)
        # Pour copier, utiliser shutil.copy
        import shutil
        shutil.copy(chemin_ancien, chemin_nouveau)
        
        print(f"Renommé : {ancien_nom} -> {nouveau_nom}")
        compteur += 1

# Utilisation
# Remplacez les chemins ci-dessous par les vôtres
source = "../data/data_images"
destination = "../data/prerender_images"

renamer_images(source, destination)