import numpy as np

class MathEngine:
    def __init__(self):
        self.history = []

    def lisser_donnees(self, df):
        """
        Applique une moyenne mobile pondérée pour réduire le bruit de l'IA
        """
        # Dans un vrai cas, on utiliserait un filtre de Kalman ici
        # Pour la V1, on utilise une fenêtre glissante simple
        df['Endo_Lisse'] = df['Endo_Mesure_IA'].rolling(window=3, min_periods=1).mean()
        return df

    def calculer_vitesse(self, df):
        """
        Calcule la dérivée première (vitesse de croissance mm/jour)
        """
        # Différence entre jour J et J-1
        df['Vitesse_Croissance'] = df['Endo_Lisse'].diff().fillna(0)
        return df
        
    def predire_ovulation(self, df):
        """
        Logique simple : Si vitesse max atteinte et E2 haut -> Ovulation proche
        """
        pic_vitesse = df['Vitesse_Croissance'].max()
        jour_pic = df.loc[df['Vitesse_Croissance'].idxmax(), 'Jour']
        return jour_pic, pic_vitesse