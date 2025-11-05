import os
import json
import gzip
import pickle
from glob import glob
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix
)


# ==========================
# Función para leer y limpiar datos
# ==========================
def cargar_dataset(ruta_archivo):
    datos = pd.read_csv(ruta_archivo, compression="zip")
    datos = datos.rename(columns={"default payment next month": "default"})
    
    if "ID" in datos.columns:
        datos = datos.drop(columns="ID")
    
    # Filtrado de valores no válidos
    datos = datos[(datos["MARRIAGE"] != 0) & (datos["EDUCATION"] != 0)]
    datos["EDUCATION"] = datos["EDUCATION"].apply(lambda v: 4 if v > 4 else v)
    
    return datos.dropna()


# ==========================
# Cálculo de métricas
# ==========================
def obtener_metricas(nombre_conjunto, reales, predichos):
    return {
        "type": "metrics",
        "dataset": nombre_conjunto,
        "precision": precision_score(reales, predichos, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(reales, predichos),
        "recall": recall_score(reales, predichos, zero_division=0),
        "f1_score": f1_score(reales, predichos, zero_division=0)
    }


# ==========================
# Matriz de confusión
# ==========================
def generar_matriz_conf(nombre_conjunto, reales, predichos):
    tn, fp, fn, tp = confusion_matrix(reales, predichos).ravel()
    return {
        "type": "cm_matrix",
        "dataset": nombre_conjunto,
        "true_0": {"predicted_0": int(tn), "predicted_1": int(fp)},
        "true_1": {"predicted_0": int(fn), "predicted_1": int(tp)},
    }


# ==========================
# Proceso principal
# ==========================
def ejecutar_modelo():
    # --- Cargar datos ---
    train_df = cargar_dataset("files/input/train_data.csv.zip")
    test_df = cargar_dataset("files/input/test_data.csv.zip")

    X_train, y_train = train_df.drop(columns="default"), train_df["default"]
    X_test, y_test = test_df.drop(columns="default"), test_df["default"]

    cat_features = ["SEX", "EDUCATION", "MARRIAGE"]
    num_features = [c for c in X_train.columns if c not in cat_features]

    # --- Preprocesamiento ---
    transformador = ColumnTransformer([
        ("categorical", OneHotEncoder(), cat_features),
        ("numerical", StandardScaler(), num_features)
    ])

    # --- Definición del modelo ---
    red_neuronal = Pipeline([
        ("preprocesamiento", transformador),
        ("selector", SelectKBest(score_func=f_classif, k=20)),
        ("reductor", PCA(n_components=None)),
        ("clasificador", MLPClassifier(
            hidden_layer_sizes=(50, 30, 40, 60),
            alpha=0.26,
            learning_rate_init=0.001,
            max_iter=15000,
            random_state=21
        ))
    ])

    # --- Validación cruzada (sin cambios en hiperparámetros) ---
    grid_search = GridSearchCV(
        red_neuronal,
        param_grid={},
        cv=10,
        scoring="balanced_accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    # --- Limpieza y guardado del modelo ---
    carpeta_modelos = Path("files/models")
    if carpeta_modelos.exists():
        for archivo in glob(str(carpeta_modelos / "*")):
            os.remove(archivo)
    carpeta_modelos.mkdir(parents=True, exist_ok=True)

    with gzip.open(carpeta_modelos / "model.pkl.gz", "wb") as salida:
        pickle.dump(grid_search, salida)

    # --- Predicciones ---
    pred_train = grid_search.predict(X_train)
    pred_test = grid_search.predict(X_test)

    # --- Cálculo de métricas y matrices ---
    reportes = [
        obtener_metricas("train", y_train, pred_train),
        obtener_metricas("test", y_test, pred_test),
        generar_matriz_conf("train", y_train, pred_train),
        generar_matriz_conf("test", y_test, pred_test)
    ]

    # --- Guardado de resultados ---
    carpeta_salida = Path("files/output")
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    with open(carpeta_salida / "metrics.json", "w", encoding="utf-8") as salida_json:
        for registro in reportes:
            salida_json.write(json.dumps(registro) + "\n")


# ==========================
# Ejecución directa
# ==========================
if __name__ == "__main__":
    ejecutar_modelo()
