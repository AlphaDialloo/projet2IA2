import os
import numpy as np
import joblib
import streamlit as st
from PIL import Image

from descripteurs import extract_features
from scipy.spatial.distance import euclidean, cityblock, chebyshev, canberra




st.set_page_config(
    page_title="CBIR – Recherche d’Images",
    layout="wide"
)

st.title(" APPLICATION DES IMAGES BASÉE SUR LE CONTENU (CBIR) ")
st.write("Descripteurs utilisés : **GLCM + Haralick**")



MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
DATASET_DIR = "Projet-2-CBIR/DataSet"




if not os.path.exists(MODELS_DIR):
    st.error("Dossier 'models/' introuvable. Lance classification.py.")
    st.stop()

model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl")]

if not model_files:
    st.error(" Aucun modèle trouvé. Lance classification.py.")
    st.stop()

model_path = os.path.join(MODELS_DIR, model_files[0])
model = joblib.load(model_path)

st.success(f" Modèle chargé : {model_files[0]}")



signatures_path = os.path.join(
    OUTPUTS_DIR, "signatures_glcm_haralick_RGB.npy"
)

if not os.path.exists(signatures_path):
    st.error(" Signatures introuvables. Lance extraction.py.")
    st.stop()

data = np.load(signatures_path)
X = data[:, :-1]
y = data[:, -1].astype(int)




image_paths = []
image_labels = []

for root, _, files in os.walk(DATASET_DIR):
    for f in files:
        if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp")):
            image_paths.append(os.path.join(root, f))
            image_labels.append(os.path.basename(root).lower())

image_paths = np.array(image_paths)
image_labels = np.array(image_labels)



uploaded_file = st.file_uploader(
    "Téléverser une image requête",
    type=["jpg", "png", "jpeg", "bmp"]
)

k = st.slider(
    " Nombre d’images similaires à afficher",
    min_value=1,
    max_value=10,
    value=5
)

distance_method = st.selectbox(
    " Mesure de distance",
    ["Euclidienne", "Manhattan", "Tchebychev", "Canberra"]
)




def compute_distance(a, b, method):
    if method == "Euclidienne":
        return euclidean(a, b)
    if method == "Manhattan":
        return cityblock(a, b)
    if method == "Tchebychev":
        return chebyshev(a, b)
    if method == "Canberra":
        return canberra(a, b)




if uploaded_file is not None:
    st.subheader(" Image requête")

    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, width=300)

    
    query_path = "query_image.jpg"
    img.save(query_path)

    
    try:
        feat_query = extract_features(query_path, mode="RGB")
        feat_query = np.array(feat_query).reshape(1, -1)
    except Exception as e:
        st.error(f" Erreur extraction : {e}")
        st.stop()

   
    predicted_class = model.predict(feat_query)[0]
    st.success(f"Classe prédite : **{predicted_class}**")

    
    idx_class = np.where(y == predicted_class)[0]

    if len(idx_class) == 0:
        st.warning("Aucune image trouvée pour cette classe.")
        st.stop()

    
    distances = []
    for i in idx_class:
        d = compute_distance(feat_query[0], X[i], distance_method)
        distances.append((d, image_paths[i]))

    distances.sort(key=lambda x: x[0])
    top_k = distances[:k]

  
    st.subheader("Images similaires")
    cols = st.columns(len(top_k))

    for col, (_, path) in zip(cols, top_k):
        try:
            col.image(path, use_container_width=True)

        except:
            col.write("Image non lisible")
