import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from mahotas.features import haralick



GLCM_PROPS = [
    'contrast',
    'homogeneity',
    'correlation',
    'dissimilarity',
    'energy',
    'ASM'
]

DISTANCES = [1]
ANGLES = [np.pi / 2]




def _check_image_gray(chemin):
    
    img = cv2.imread(chemin, 0)
    if img is None:
        raise ValueError(f"Image illisible : {chemin}")
    return img


def _check_image_rgb(chemin):
    
    img_bgr = cv2.imread(chemin)
    if img_bgr is None:
        raise ValueError(f"Image illisible : {chemin}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _glcm_features(img):
  
    glcm = graycomatrix(
        img,
        distances=DISTANCES,
        angles=ANGLES,
        symmetric=True,
        normed=True
    )
    return [graycoprops(glcm, p)[0, 0] for p in GLCM_PROPS]



def glcm_gray(chemin):
    img = _check_image_gray(chemin)
    return [float(x) for x in _glcm_features(img)]


def haralick_feat(chemin):
    img = _check_image_gray(chemin)
    return haralick(img).mean(axis=0).astype(float).tolist()


def concat_glcm_haralick(chemin):
    return glcm_gray(chemin) + haralick_feat(chemin)



def glcm_RGB(chemin):
    img_rgb = _check_image_rgb(chemin)
    features = []

    for i in range(3):  # R, G, B
        features.extend(_glcm_features(img_rgb[:, :, i]))

    return [float(x) for x in features]


def haralick_feat_RGB(chemin):
    img_rgb = _check_image_rgb(chemin)
    features = []

    for i in range(3):  # R, G, B
        features.extend(haralick(img_rgb[:, :, i]).mean(axis=0))

    return [float(x) for x in features]


def concat_glcm_haralick_RGB(chemin):
    return glcm_RGB(chemin) + haralick_feat_RGB(chemin)



def extract_features(chemin, mode="RGB"):
    """
    Extraction  des caractéristiques.

    mode = "GRAY"  → GLCM + Haralick (niveaux de gris)
    mode = "RGB"   → GLCM + Haralick (R,G,B concaténés)
    """
    if mode.upper() == "GRAY":
        return concat_glcm_haralick(chemin)
    elif mode.upper() == "RGB":
        return concat_glcm_haralick_RGB(chemin)
    else:
        raise ValueError("Mode non reconnu : utiliser 'GRAY' ou 'RGB'")
