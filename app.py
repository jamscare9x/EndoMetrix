import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Nos modules internes
from src.generator import CycleGenerator
from src.math_engine import MathEngine
from src.vision import EndoVision

st.set_page_config(page_title="EndoMetrix Prototype", layout="wide")

st.title("🧬 EndoMetrix: Suivi de Cycle Multimodal")

# Création des onglets pour naviguer entre Simulation et Réalité
tab_simu, tab_upload = st.tabs(["🧪 Simulateur Mathématique", "📷 Analyse Échographie (IA)"])

# --- ONGLET 1 : SIMULATION (Le code que vous aviez déjà) ---
with tab_simu:
    st.markdown("### Générateur de Patientes Virtuelles")
    col_param, col_graph = st.columns([1, 3])

    with col_param:
        duree = st.slider("Durée du cycle (jours)", 21, 35, 28)
        bruit = st.slider("Niveau de bruit IA", 0.1, 2.0, 0.5)
        
        if st.button("Générer Nouvelle Patiente"):
            df = CycleGenerator.generate_patient(duree, bruit)
            engine = MathEngine()
            df = engine.lisser_donnees(df)
            df = engine.calculer_vitesse(df)
            st.session_state['data'] = df

    with col_graph:
        if 'data' in st.session_state:
            df = st.session_state['data']
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(df['Jour'], df['Endo_Mesure_IA'], 'r.', alpha=0.3, label='IA Brute')
            ax.plot(df['Jour'], df['Endo_Lisse'], 'g-', linewidth=2, label='Maths (Lissé)')
            ax.plot(df['Jour'], df['Endo_Reel'], 'b--', alpha=0.5, label='Vérité')
            ax.legend()
            st.pyplot(fig)
            
            jour_pic, vitesse = MathEngine().predire_ovulation(df)
            if vitesse > 0.8:
                st.success(f"Pic de croissance détecté à J{int(jour_pic)} (Vitesse: {vitesse:.2f} mm/j)")

# --- ONGLET 2 : ANALYSE RÉELLE (Le nouveau code) ---
# ... (début du fichier identique)

# --- DANS L'ONGLET 2 : ANALYSE RÉELLE ---
with tab_upload:
    st.markdown("### Importation d'Échographie")
    
    col_upload, col_result = st.columns([1, 2])

    uploaded_file = st.sidebar.file_uploader("Choisir une image", type=['png', 'jpg', 'jpeg'])

    if uploaded_file is not None:
        # Ouverture avec PIL
        image_source = Image.open(uploaded_file)
        
        # Instanciation et Traitement
        vision_model = EndoVision()
        epaisseur, image_traitee = vision_model.predire_epaisseur(image_source)

        with col_upload:
            st.image(image_source, caption="1. Image Originale (Bruitée)", use_container_width=True)

        with col_result:
            # On affiche l'image traitée par OpenCV
            st.image(image_traitee, caption="2. Image Traitée (CLAHE + Denoise)", use_container_width=True, clamp=True)
            
            st.markdown("---")
            st.metric(label="Épaisseur Estimée (Simulation IA)", value=f"{epaisseur} mm")
            
            st.info("Notez comment le filtre CLAHE a renforcé les contrastes pour aider l'IA à voir les bords de l'endomètre.")