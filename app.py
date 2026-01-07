from flask import Flask, render_template, jsonify
import pandas as pd
import joblib
import json
import os
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

import joblib
app = Flask(__name__)
NUEVOS_FILE = "data/accidentes_nuevos.csv"
HISTORICO_FILE = "data/dataSSE_17122021_c (2).csv"
UMBRAL_LOTE = 5  # cantidad de accidentes para mover al histórico

# ===============================
# Cargar modelos
# ===============================
dbscan = joblib.load("models/dbscan_model.pkl")
kmeans_pipeline = joblib.load("models/kmeans_pipeline.pkl")
isolation_forest = joblib.load("models/isolation_forest.pkl")
scaler_coords = joblib.load("models/scaler_coords.pkl")
iso_scaler = joblib.load("models/iso_scaler.pkl")

# Variable global para tracking de cambios
CSV_FILE = "data/accidentes_procesados (2).csv"
last_modified_time = None

# Función para cargar los datos
def cargar_datos():
    df = pd.read_csv(CSV_FILE)
    df["FECHA_ACC"] = pd.to_datetime(df["FECHA_ACC"])
    return df

def obtener_ultima_modificacion():
    """Retorna el timestamp de la última modificación del CSV"""
    try:
        return os.path.getmtime(CSV_FILE)
    except:
        return None
# ===============================
# CONFIGURACIÓN DE ARCHIVO
# ===============================
NUEVOS_FILE = "data/accidentes_nuevos.csv"

COLUMNAS = [
    "FECHA_CORTE",
    "NRO_REPORTE",
    "FECHA_ACC",
    "HORA_ACC",
    "MODALIDAD_ACC",
    "CANT_FALLECIDOS",
    "CANT_HERIDOS",
    "LATITUD",
    "LONGITUD",
    "PROGRESIVA",
    "CODIGO_VIA",
    "DEPARTAMENTO",
    "PROVINCIA",
    "DISTRITO"
]
def acumular_nuevos():
    if not os.path.exists(NUEVOS_FILE):
        return  # no hay nada que copiar

    # Leer nuevos
    df_nuevos = pd.read_csv(NUEVOS_FILE, sep=",")

    if len(df_nuevos) < UMBRAL_LOTE:
        return  # aún no llegamos al lote

    # Copiar al histórico directamente, sin alterar columnas ni orden
    if os.path.exists(HISTORICO_FILE):
        df_nuevos.to_csv(HISTORICO_FILE, sep=";", mode="a", header=False, index=False)
    else:
        df_nuevos.to_csv(HISTORICO_FILE, sep=";", index=False)

    # Borrar los registros copiados de accidentes nuevos
    df_nuevos.iloc[0:0].to_csv(NUEVOS_FILE, sep=",", index=False)

    print(f"{len(df_nuevos)} accidentes copiados a histórico y eliminados de nuevos.")
    reentrenar_modelos()

def reentrenar_modelos():
    # =================== Cargar histórico ===================
    df_historico = pd.read_csv(HISTORICO_FILE, sep=";", encoding="ISO-8859-1")

    # Limpiar y preparar datos
    df_historico = df_historico.dropna(subset=["LATITUD", "LONGITUD"])
    
    # Convertir fechas
    df_historico["FECHA_ACC"] = pd.to_datetime(df_historico["FECHA_ACC"], errors="coerce")
    
    # Convertir hora a número (decimal)
    if df_historico["HORA_ACC"].dtype == object:
        df_historico["HORA_ACC"] = pd.to_datetime(df_historico["HORA_ACC"], errors="coerce").dt.hour
    df_historico = df_historico.dropna(subset=["HORA_ACC"])
    
    # Reemplazar NaN numéricos
    df_historico["CANT_FALLECIDOS"] = df_historico["CANT_FALLECIDOS"].fillna(0)
    df_historico["CANT_HERIDOS"] = df_historico["CANT_HERIDOS"].fillna(0)

    # =================== DBSCAN ===================
    coords = df_historico[["LATITUD", "LONGITUD"]]
    scaler_coords.fit(coords)
    coords_scaled = scaler_coords.transform(coords)
    joblib.dump(scaler_coords, "models/scaler_coords.pkl")

    dbscan_model = DBSCAN(eps=0.15, min_samples=10)
    df_historico["ZONA_RIESGO"] = dbscan_model.fit_predict(coords_scaled)
    joblib.dump(dbscan_model, "models/dbscan_model.pkl")

    # =================== K-Means ===================
    columnas_kmeans = ["HORA_ACC","CANT_FALLECIDOS","CANT_HERIDOS","MODALIDAD_ACC","DEPARTAMENTO"]
    numeric_features = ["HORA_ACC","CANT_FALLECIDOS","CANT_HERIDOS"]
    categorical_features = ["MODALIDAD_ACC", "DEPARTAMENTO"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    kmeans_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("kmeans", KMeans(n_clusters=5, random_state=42))
    ])

    kmeans_pipeline.fit(df_historico[columnas_kmeans])
    df_historico["PATRON_ACCIDENTE"] = kmeans_pipeline.predict(df_historico[columnas_kmeans])
    joblib.dump(kmeans_pipeline, "models/kmeans_pipeline.pkl")

    # =================== Isolation Forest ===================
    features_iso = ["LATITUD","LONGITUD","HORA_ACC","CANT_HERIDOS"]
    X_iso = iso_scaler.fit_transform(df_historico[features_iso])
    joblib.dump(iso_scaler, "models/iso_scaler.pkl")

    isolation_forest_model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    df_historico["ANOMALIA"] = isolation_forest_model.fit_predict(X_iso)
    joblib.dump(isolation_forest_model, "models/isolation_forest.pkl")

    print("✅ Todos los modelos han sido reentrenados y guardados.")


# ===============================
# REGISTRO DE NUEVO ACCIDENTE
# ===============================
@app.route("/api/registrar_accidente", methods=["POST"])
def registrar_accidente():
    data = request.json

    nuevo = {
        "FECHA_CORTE": data.get("fecha_corte", ""),
        "NRO_REPORTE": data.get("nro_reporte", ""),
        "FECHA_ACC": data.get("fecha"),
        "HORA_ACC": int(data.get("hora")),
        "MODALIDAD_ACC": data.get("modalidad"),
        "CANT_FALLECIDOS": int(data.get("fallecidos")),
        "CANT_HERIDOS": int(data.get("heridos")),
        "LATITUD": float(data.get("latitud")),
        "LONGITUD": float(data.get("longitud")),
        "PROGRESIVA": data.get("progresiva", ""),
        "CODIGO_VIA": data.get("codigo_via", ""),
        "DEPARTAMENTO": data.get("departamento"),
        "PROVINCIA": data.get("provincia"),
        "DISTRITO": data.get("distrito")
    }
    
    df_nuevo = pd.DataFrame([nuevo])

    # 2️⃣ Guardar en 'accidentes_nuevos.csv'
    if not os.path.exists(NUEVOS_FILE):
        df_nuevo.to_csv(NUEVOS_FILE, index=False)
    else:
        df_nuevo.to_csv(NUEVOS_FILE, mode="a", header=False, index=False)

    # ✅ Acumulación controlada
    acumular_nuevos()
    # 3️⃣ 🔹 PROCESAMIENTO AUTOMÁTICO CON MODELOS

    # --- DBSCAN: asignar al cluster más cercano ---
    # Cargar datos históricos para usar clusters existentes
    df_historico = pd.read_csv("data/accidentes_procesados.csv")
    coords_historico = scaler_coords.transform(df_historico[["LATITUD", "LONGITUD"]])
    labels_historico = df_historico["ZONA_RIESGO"].values

    # Coordenadas del nuevo accidente
    coords_nuevo = scaler_coords.transform(df_nuevo[["LATITUD", "LONGITUD"]])

    # Buscar el cluster más cercano
    closest_idx, distances = pairwise_distances_argmin_min(coords_nuevo, coords_historico)
    zona_riesgo = labels_historico[closest_idx[0]]
    df_nuevo["ZONA_RIESGO"] = zona_riesgo


    # --- K-Means ---
    # Columnas usadas por K-Means
    columnas_kmeans = ["HORA_ACC","CANT_FALLECIDOS","CANT_HERIDOS","MODALIDAD_ACC","DEPARTAMENTO"]
    # Predecir patrón
    patron_accidente = kmeans_pipeline.predict(df_nuevo[columnas_kmeans])
    df_nuevo["PATRON_ACCIDENTE"] = patron_accidente


    # --- Isolation Forest ---
    # Escalar columnas para Isolation Forest
    features_iso = ["LATITUD","LONGITUD","HORA_ACC","CANT_HERIDOS"]
    features_scaled = iso_scaler.transform(df_nuevo[features_iso])
    # Predecir anomalía
    anomalia = isolation_forest.predict(features_scaled)
    df_nuevo["ANOMALIA"] = anomalia




    # 4️⃣ Guardar en 'accidentes_procesados.csv'
    PROCESADOS_FILE = "data/accidentes_procesados.csv"
    if not os.path.exists(PROCESADOS_FILE):
        df_nuevo.to_csv(PROCESADOS_FILE, index=False)
    else:
        df_nuevo.to_csv(PROCESADOS_FILE, mode="a", header=False, index=False)

    return jsonify({"status": "ok"})



# ===============================
# Nueva ruta para verificar cambios
# ===============================
@app.route('/api/check_updates')
def check_updates():
    """Verifica si el archivo CSV ha sido modificado"""
    global last_modified_time
    
    current_modified = obtener_ultima_modificacion()
    
    if last_modified_time is None:
        last_modified_time = current_modified
        return jsonify({"updated": False})
    
    if current_modified != last_modified_time:
        last_modified_time = current_modified
        return jsonify({
            "updated": True,
            "timestamp": datetime.fromtimestamp(current_modified).isoformat()
        })
    
    return jsonify({"updated": False})

# ===============================
# Rutas existentes
# ===============================

@app.route('/')
def index():
    global last_modified_time
    last_modified_time = obtener_ultima_modificacion()
    return render_template('index.html')

@app.route('/api/stats')
def get_stats():
    """Estadísticas generales"""

    # Cargar los datos más recientes
    df = cargar_datos()

    # Zonas de riesgo
    zonas_riesgo = df[df["ZONA_RIESGO"] != -1]["ZONA_RIESGO"].nunique()

    # Patrones detectados
    patrones = df["PATRON_ACCIDENTE"].nunique()

    # Anomalías recientes
    df_sorted = df.sort_values("FECHA_ACC", ascending=False)
    anomalias_recientes = df_sorted.head(1000)["ANOMALIA"].value_counts().get(-1, 0)

    # Zona más peligrosa
    zona_peligrosa = (
        df[df["ZONA_RIESGO"] != -1]
        .groupby("ZONA_RIESGO")
        .size()
        .idxmax()
    )

    zona_data = df[df["ZONA_RIESGO"] == zona_peligrosa]

    zona_info = {
        "cluster_id": int(zona_peligrosa),
        "departamento": zona_data["DEPARTAMENTO"].mode()[0] if not zona_data.empty else "N/A",
        "total_accidentes": int(len(zona_data)),
        "fallecidos": int(zona_data["CANT_FALLECIDOS"].sum()),
        "heridos": int(zona_data["CANT_HERIDOS"].sum()),
        "hora_pico": int(zona_data["HORA_ACC"].mode()[0]) if not zona_data.empty else 0
    }

    # Patrones con descripción
    patrones_info = []
    for patron in df["PATRON_ACCIDENTE"].unique():
        patron_data = df[df["PATRON_ACCIDENTE"] == patron]

        modalidad_comun = patron_data["MODALIDAD_ACC"].mode()[0] if not patron_data.empty else "N/A"
        hora_promedio = int(patron_data["HORA_ACC"].mean())
        porcentaje = (len(patron_data) / len(df)) * 100

        if hora_promedio >= 20 or hora_promedio <= 6:
            tiempo = "Nocturnos"
        else:
            tiempo = "Diurnos"

        descripcion = f"{modalidad_comun}s {tiempo}"

        patrones_info.append({
            "id": int(patron),
            "descripcion": descripcion,
            "porcentaje": round(porcentaje, 1),
            "total": int(len(patron_data))
        })

    return jsonify({
        "zonas_riesgo": int(zonas_riesgo),
        "patrones": int(patrones),
        "anomalias_recientes": int(anomalias_recientes),
        "zona_peligrosa": zona_info,
        "patrones_detectados": patrones_info
    })

@app.route('/api/map_data')
def get_map_data():
    """Datos para el mapa"""

    # Cargar los datos más recientes
    df = cargar_datos()

    df_clusters = df[df["ZONA_RIESGO"] != -1].copy()
    map_data = []

    for cluster_id in df_clusters["ZONA_RIESGO"].unique():
        cluster_data = df_clusters[df_clusters["ZONA_RIESGO"] == cluster_id]
        total_accidentes = len(cluster_data)

        if total_accidentes > 100:
            nivel = "alto"
            color = "#dc3545"
        elif total_accidentes > 50:
            nivel = "medio"
            color = "#fd7e14"
        else:
            nivel = "bajo"
            color = "#ffc107"

        puntos = cluster_data.head(50)[[ 
            "LATITUD", "LONGITUD", "MODALIDAD_ACC", "FECHA_ACC", "CANT_FALLECIDOS", "CANT_HERIDOS"
        ]].to_dict("records")

        for punto in puntos:
            punto["FECHA_ACC"] = str(punto["FECHA_ACC"])

        map_data.append({
            "cluster_id": int(cluster_id),
            "nivel_riesgo": nivel,
            "color": color,
            "total_accidentes": int(total_accidentes),
            "centro_lat": float(cluster_data["LATITUD"].mean()),
            "centro_lon": float(cluster_data["LONGITUD"].mean()),
            "puntos": puntos
        })

    anomalias = df[df["ANOMALIA"] == -1][[ 
        "LATITUD", "LONGITUD", "MODALIDAD_ACC", "FECHA_ACC", "CANT_FALLECIDOS"
    ]].head(100).to_dict("records")

    for a in anomalias:
        a["FECHA_ACC"] = str(a["FECHA_ACC"])

    return jsonify({
        "clusters": map_data,
        "anomalias": anomalias
    })

@app.route('/api/timeline')
def get_timeline():
    # Cargar los datos más recientes
    df = cargar_datos()

    df_timeline = df.copy()
    df_timeline["MES"] = df_timeline["FECHA_ACC"].dt.to_period("M").astype(str)

    timeline = df_timeline.groupby("MES").size().reset_index(name="accidentes")
    return jsonify(timeline.to_dict("records"))

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)