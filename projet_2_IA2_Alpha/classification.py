import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression




csv_path = "outputs/signatures_glcm_haralick_RGB.csv"

if not os.path.exists(csv_path):
    raise FileNotFoundError(
        "Le fichier de caractéristiques n'existe pas. "
        "Lance extraction.py avant la classification."
    )

data = pd.read_csv(csv_path)


X = data.iloc[:, :-1].values.astype(float)
y = data.iloc[:, -1].values.astype(int)

print(" Shape X :", X.shape)
print(" Shape y :", y.shape)




X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)




models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", probability=True),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=2000)
}




results = []
best_model = None
best_f1 = 0.0
best_name = ""

for name, model in models.items():
    print("\n==============================")
    print("Modèle :", name)
    print("==============================")

    
    model.fit(X_train, y_train)

   
    y_pred = model.predict(X_test)

    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)

    print("Accuracy :", acc)
    print("Precision :", prec)
    print("Recall :", rec)
    print("F1-score :", f1)
    print("Matrice de confusion :\n", cm)
    print("\nRapport de classification :\n",
          classification_report(y_test, y_pred))

    results.append([name, acc, prec, rec, f1])

   
    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name



results_df = pd.DataFrame(
    results,
    columns=["Modèle", "Accuracy", "Precision", "Recall", "F1-score"]
)

print("\n==============================")
print("TABLEAU COMPARATIF FINAL")
print("==============================")
print(results_df)


os.makedirs("models", exist_ok=True)
model_path = f"models/best_model_{best_name}.pkl"
joblib.dump(best_model, model_path)

print("\n Meilleur modèle :", best_name)
print("F1-score :", best_f1)
print("Modèle sauvegardé :", model_path)
