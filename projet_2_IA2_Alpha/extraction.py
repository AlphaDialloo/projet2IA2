import os
import numpy as np
import pandas as pd

import descripteurs as desc


dict_class = {
    'bear': 0, 'bee': 1, 'beetle': 2, 'bison': 3, 'boar': 4,
    'butterfly': 5, 'cat': 6, 'caterpillar': 7, 'chimpanzee': 8,
    'cockroach': 9, 'cow': 10, 'coyote': 11, 'crab': 12, 'crow': 13,
    'deer': 14, 'dog': 15, 'dolphin': 16, 'donkey': 17,
    'dragonfly': 18, 'duck': 19
}



def extraction_caracteristiques(chemin_dossier, mode="RGB"):
    
    X = []
    y = []

    total = 0
    acceptées = 0

    for root, _, files in os.walk(chemin_dossier):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                total += 1

                path = os.path.join(root, file)
                class_name = os.path.basename(root).lower().strip()

                if class_name not in dict_class:
                    continue

                try:
                    
                    features = desc.extract_features(path, mode=mode)

                    X.append(features)
                    y.append(dict_class[class_name])
                    acceptées += 1

                except Exception as e:
                    print(" Image ignorée :", path)
                    print("   Raison :", e)

    print("TOTAL images trouvées :", total)
    print("IMAGES acceptées :", acceptées)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)

    return X, y


def sauvegarde(X, y, nom="glcm_haralick_RGB"):
   
    os.makedirs("outputs", exist_ok=True)

    data = np.column_stack((X, y))

    
    np.save(os.path.join("outputs", f"signatures_{nom}.npy"), data)

    # Sauvegarde CSV
    df = pd.DataFrame(data)
    df.to_csv(os.path.join("outputs", f"signatures_{nom}.csv"), index=False)

    print("\nDossier de sortie :", os.path.abspath("outputs"))
    print(f"Fichiers créés : signatures_{nom}.npy et signatures_{nom}.csv")
    print("Shape X :", X.shape)
    print(" Shape y :", y.shape)



def main():
    chemin_dossier = r"C:\Users\Public\Documents\automne_2025\IA2-Cours\projet_2\Projet-2-CBIR\DataSet"

    # mode = "RGB" (recommandé) ou "GRAY"
    X, y = extraction_caracteristiques(chemin_dossier, mode="RGB")
    sauvegarde(X, y, nom="glcm_haralick_RGB")


if __name__ == "__main__":
    main()
