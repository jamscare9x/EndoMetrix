import numpy as np
import pandas as pd

class CycleGenerator:
    @staticmethod
    def generate_patient(duree_cycle=28, bruit_echo=0.5):
        jours = np.arange(1, duree_cycle + 1)
        jour_ovulation = int(duree_cycle / 2) 
        
        # Simulation Oestradiol (E2)
        e2 = 30 + 250 * np.exp(-0.5 * ((jours - (jour_ovulation - 2)) / 3.0)**2)
        
        # Simulation Endomètre Réel (Conséquence de E2)
        epaisseur_reelle = []
        e = 2.0
        for j, val_e2 in enumerate(e2):
            if jours[j] <= 5: e = max(1.0, e - 0.5)
            else: e += (val_e2 / 500) * (14 - e) * 0.2
            epaisseur_reelle.append(e)
        
        # Simulation Mesure Bruitée (Ce que voit l'IA)
        mesure_ia = np.array(epaisseur_reelle) + np.random.normal(0, bruit_echo, len(jours))
        
        return pd.DataFrame({
            'Jour': jours,
            'E2_Sang': np.round(e2, 0),
            'Endo_Reel': np.array(epaisseur_reelle),
            'Endo_Mesure_IA': np.maximum(0, mesure_ia) # Pas de mesure négative
        })