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
with tab_upload:
    st.markdown("### Importation d'Échographie")
    st.info("Chargez une image pour tester le pipeline de Vision par Ordinateur.")

    col_img, col_res = st.columns([1, 1])

    # 1. Le Widget d'Upload
    uploaded_file = st.sidebar.file_uploader("Choisir une image d'échographie", type=['png', 'jpg', 'jpeg'])

    if uploaded_file is not None:
        # 2. Affichage de l'image
        image = Image.open(uploaded_file)
        with col_img:
            st.image(image, caption="Image source", use_container_width=True)

        # 3. Appel à l'IA (Module Vision)
        with col_res:
            st.markdown("#### 🔍 Analyse en cours...")
            
            # Instanciation de notre classe Vision
            vision_model = EndoVision()
            
            # Prédiction (Simulée pour l'instant)
            # On passe le nom du fichier pour simuler le traitement
            epaisseur_predite = vision_model.predire_epaisseur(uploaded_file.name)
            
            # Affichage du résultat style "Dashboard Médical"
            st.metric(label="Épaisseur Mesurée (IA)", value=f"{epaisseur_predite} mm")
            
            # Petite logique conditionnelle pour montrer l'interactivité
            if epaisseur_predite < 6.0:
                st.warning("Endomètre fin (Phase folliculaire précoce ou post-règles)")
            elif 6.0 <= epaisseur_predite <= 12.0:
                st.success("Endomètre optimal (Phase proliférative / Péri-ovulatoire)")
            else:
                st.warning("Endomètre épais (Phase sécrétoire ou Hyperplasie possible)")

    else:
        with col_img:
            # Placeholder visuel quand rien n'est chargé
            st.markdown("*En attente d'image...*")