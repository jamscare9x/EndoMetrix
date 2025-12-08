import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2
import math
from streamlit_drawable_canvas import st_canvas

# Nos modules internes
from src.generator import CycleGenerator
from src.math_engine import MathEngine
from src.vision import EndoVision

st.set_page_config(page_title="EndoMetrix Prototype", layout="wide")
st.title("🧬 EndoMetrix: Suivi de Cycle Multimodal")

tab_simu, tab_upload = st.tabs(["🧪 Simulateur Mathématique", "📷 Analyse Échographie (IA)"])

# --- FONCTION UTILITAIRE ---
def mesurer_epaisseur_mask_redimensionne(masque_original_taille):
    dist = cv2.distanceTransform(masque_original_taille, cv2.DIST_L2, 5)
    if np.max(dist) == 0: return 0
    return 2 * np.max(dist)

# --- ONGLET 1 : SIMULATION (Inchangé) ---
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
            ax.legend()
            st.pyplot(fig)

# --- ONGLET 2 : ANALYSE RÉELLE ---
with tab_upload:
    
    uploaded_file = st.sidebar.file_uploader("Choisir une image", type=['png', 'jpg', 'jpeg'])

    if uploaded_file is not None:
        st.info("📏 **Calibration :** Tracez un trait rouge le long de la règle graduée.")

        # 1. PRÉPARATION IMAGE
        # On force la conversion RGB immédiatement pour éviter les soucis de canal Alpha (Transparence)
        image_source_raw = Image.open(uploaded_file).convert("RGB")
        
        # Calcul des dimensions pour l'affichage (Max 700px de large)
        DISPLAY_WIDTH = 700
        w_raw, h_raw = image_source_raw.size
        aspect_ratio = h_raw / w_raw
        DISPLAY_HEIGHT = int(DISPLAY_WIDTH * aspect_ratio)
        
        # Image redimensionnée spécifiquement pour le Canvas
        image_display = image_source_raw.resize((DISPLAY_WIDTH, DISPLAY_HEIGHT))
        
        # --- MODE DÉBOGAGE (Si l'image ne s'affiche pas, cochez ceci) ---
        if st.checkbox("🆘 L'image ne s'affiche pas ? Cliquez ici pour voir l'image brute"):
            st.image(image_display, caption="Image Brute (Contrôle)", width=DISPLAY_WIDTH)

        # 2. CANVAS (Pleine largeur, pas de colonnes)
        # Clé unique basée sur le fichier ET sa taille pour forcer le refresh
        canvas_key = f"canvas_{uploaded_file.name}_{uploaded_file.size}"
        
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",
            stroke_width=3,
            stroke_color="#FF0000",
            background_image=image_display, # L'image PIL redimensionnée
            update_streamlit=True,
            height=DISPLAY_HEIGHT,
            width=DISPLAY_WIDTH,
            drawing_mode="line",
            display_toolbar=True,
            key=canvas_key,
        )

        # 3. FORMULAIRE DE CALIBRATION (En dessous du Canvas)
        st.markdown("---")
        st.markdown("#### Paramètres de mesure")
        
        # On remet des colonnes juste pour les petits champs inputs
        col_calib_1, col_calib_2, col_calib_3 = st.columns([1, 1, 2])
        
        with col_calib_1:
            valeur_regle = st.number_input("Distance tracée", value=10.0, step=0.5)
        with col_calib_2:
            unite = st.selectbox("Unité", ["mm", "cm"])
            if unite == "cm": reference_mm = valeur_regle * 10.0
            else: reference_mm = valeur_regle
            
        # CALCUL DU RATIO
        pixel_ratio = 0.05
        with col_calib_3:
            if canvas_result.json_data is not None:
                objects = canvas_result.json_data["objects"]
                if len(objects) > 0:
                    obj = objects[-1]
                    dist_px = math.sqrt(obj["width"]**2 + obj["height"]**2)
                    
                    if dist_px > 5:
                        pixel_ratio = reference_mm / dist_px
                        st.success(f"✅ Ratio : 1 px = {pixel_ratio:.4f} mm")
                    else:
                        st.warning("Trait trop court.")
                else:
                    st.info("En attente de tracé...")

        # --- 4. RÉSULTATS IA ---
        st.markdown("### 2. Analyse Automatique")
        
        vision_model = EndoVision()
        _, masque_predit = vision_model.predire_epaisseur(image_source_raw)

        col_visu, col_res = st.columns([1, 1])

        if masque_predit is None:
            st.error("Erreur IA")
        else:
            masque_predit = masque_predit.astype(np.uint8)
            # Resize masque pour affichage
            masque_display = cv2.resize(masque_predit, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            img_bg_display = np.array(image_display)

            # Calculs
            epaisseur_px_finale = mesurer_epaisseur_mask_redimensionne(masque_display)
            epaisseur_mm_finale = epaisseur_px_finale * pixel_ratio
            
            # Affichage Image Résultat
            with col_visu:
                calque_vert = np.zeros_like(img_bg_display)
                calque_vert[:] = [0, 255, 0]
                masque_binaire = (masque_display > 0).astype(np.uint8)
                overlay = cv2.bitwise_and(calque_vert, calque_vert, mask=masque_binaire)
                resultat_visuel = cv2.addWeighted(img_bg_display, 1.0, overlay, 0.4, 0)
                
                st.image(resultat_visuel, caption="Segmentation IA", use_column_width=True)

            # Métriques
            with col_res:
                st.metric("Épaisseur Mesurée", f"{epaisseur_mm_finale:.2f} mm")
                
                if epaisseur_mm_finale < 6.0:
                    st.info("Cycle : Phase Post-Menstruelle")
                elif 6.0 <= epaisseur_mm_finale < 14.0:
                    st.success("Cycle : Phase Proliférative (Favorable)")
                elif epaisseur_mm_finale >= 14.0:
                    st.warning("Cycle : Phase Sécrétoire")