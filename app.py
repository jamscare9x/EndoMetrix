import streamlit as st
import matplotlib.pyplot as plt
from src.generator import CycleGenerator
from src.math_engine import MathEngine

st.set_page_config(page_title="EndoMetrix Prototype", layout="wide")

st.title("🧬 EndoMetrix: Suivi de Cycle Multimodal")
st.markdown("Combinaison IA + Maths pour la détection de phase.")

# --- SIDEBAR : PARAMÈTRES ---
st.sidebar.header("Paramètres Simulation")
duree = st.sidebar.slider("Durée du cycle (jours)", 21, 35, 28)
bruit = st.sidebar.slider("Niveau de bruit IA (Incertitude)", 0.1, 2.0, 0.5)

if st.sidebar.button("Générer Nouvelle Patiente"):
    # 1. Génération
    df = CycleGenerator.generate_patient(duree, bruit)
    
    # 2. Traitement Mathématique
    engine = MathEngine()
    df = engine.lisser_donnees(df)
    df = engine.calculer_vitesse(df)
    
    # Stockage en session pour ne pas perdre les données au reload
    st.session_state['data'] = df

# --- AFFICHAGE PRINCIPAL ---
if 'data' in st.session_state:
    df = st.session_state['data']
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Analyse Temporelle")
        fig, ax = plt.subplots(figsize=(10, 4))
        # Donnée brute (points rouges)
        ax.scatter(df['Jour'], df['Endo_Mesure_IA'], color='red', alpha=0.3, label='Mesure Brute (IA)')
        # Donnée lissée mathématiquement (ligne verte)
        ax.plot(df['Jour'], df['Endo_Lisse'], color='green', linewidth=2, label='Correction Mathématique')
        # Vérité terrain (ligne pointillée bleue)
        ax.plot(df['Jour'], df['Endo_Reel'], color='blue', linestyle='--', alpha=0.5, label='Vérité Biologique')
        
        ax.set_ylabel("Épaisseur (mm)")
        ax.set_xlabel("Jours du Cycle")
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.subheader("Diagnostic Mathématique")
        jour_pic, vitesse_max = MathEngine().predire_ovulation(df)
        
        st.metric("Vitesse Max Croissance", f"{vitesse_max:.2f} mm/jour")
        st.metric("Jour Croissance Max", f"J{int(jour_pic)}")
        
        if vitesse_max > 0.8:
            st.success("✅ Dynamique Ovulatoire Détectée")
        else:
            st.warning("⚠️ Cycle anovulatoire ou phase stable")

    # Afficher les données brutes
    with st.expander("Voir les données brutes"):
        st.dataframe(df)

else:
    st.info("Cliquez sur 'Générer Nouvelle Patiente' pour commencer.")