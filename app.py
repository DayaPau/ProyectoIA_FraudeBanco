# ============================================================
# SISTEMA DE DETECCIÓN DE FRAUDE FINANCIERO
# Banco Cotopaxi S.A.
# Modelo: Reglas de negocio + Random Forest
# Interfaz gráfica: Streamlit
# ============================================================

import os
import zipfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# ============================================================
# CONFIGURACIÓN GENERAL DE LA APP
# ============================================================

st.set_page_config(
    page_title="Detección de Fraude Financiero",
    page_icon="💳",
    layout="wide"
)

RANDOM_STATE = 42


# ============================================================
# FUNCIÓN PARA CARGAR EL DATASET
# ============================================================

@st.cache_data
def cargar_dataset():
    """
    Carga el dataset desde creditcard.csv o creditcard.csv.zip.
    El dataset debe estar en la misma carpeta que app.py.
    """

    ruta_csv = Path("creditcard.csv")
    ruta_zip = Path("creditcard.csv.zip")

    if ruta_csv.exists():
        datos = pd.read_csv(ruta_csv)
        return datos

    if ruta_zip.exists():
        with zipfile.ZipFile(ruta_zip, "r") as archivo_zip:
            archivos = archivo_zip.namelist()
            archivo_csv = [a for a in archivos if a.endswith(".csv")][0]

            with archivo_zip.open(archivo_csv) as archivo:
                datos = pd.read_csv(archivo)

        return datos

    st.error(
        "No se encontró el dataset. Coloca creditcard.csv o creditcard.csv.zip "
        "en la misma carpeta donde está app.py."
    )
    st.stop()


# ============================================================
# FUNCIÓN PARA ENTRENAR EL MODELO
# ============================================================

@st.cache_resource
def entrenar_modelo(datos, tamanio_muestra, n_estimators, max_depth):
    """
    Entrena un modelo Random Forest.

    Para que la app no sea demasiado pesada, se usa una muestra estratificada.
    Estratificada significa que se mantiene la proporción de fraude y no fraude.
    """

    X = datos.drop(columns=["Class"])
    y = datos["Class"]

    # Si el dataset es grande, tomamos una muestra para que la app sea más rápida.
    if tamanio_muestra < len(datos):
        X_muestra, _, y_muestra, _ = train_test_split(
            X,
            y,
            train_size=tamanio_muestra,
            stratify=y,
            random_state=RANDOM_STATE
        )
    else:
        X_muestra = X
        y_muestra = y

    # División entrenamiento / prueba.
    X_train, X_test, y_train, y_test = train_test_split(
        X_muestra,
        y_muestra,
        test_size=0.20,
        stratify=y_muestra,
        random_state=RANDOM_STATE
    )

    modelo = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    inicio = time.perf_counter()
    modelo.fit(X_train, y_train)
    tiempo_entrenamiento = time.perf_counter() - inicio

    probabilidades = modelo.predict_proba(X_test)[:, 1]

    return modelo, X_train, X_test, y_train, y_test, probabilidades, tiempo_entrenamiento


# ============================================================
# FUNCIÓN PARA CALCULAR MÉTRICAS
# ============================================================

def calcular_metricas(y_test, probabilidades, umbral):
    """
    Convierte probabilidades en predicciones según un umbral.
    Luego calcula las métricas principales de clasificación.
    """

    predicciones = (probabilidades >= umbral).astype(int)

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])
    tn, fp, fn, tp = matriz.ravel()

    metricas = {
        "accuracy": accuracy_score(y_test, predicciones),
        "precision": precision_score(y_test, predicciones, zero_division=0),
        "recall": recall_score(y_test, predicciones, zero_division=0),
        "f1": f1_score(y_test, predicciones, zero_division=0),
        "f2": fbeta_score(y_test, predicciones, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilidades),
        "pr_auc": average_precision_score(y_test, probabilidades),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "matriz": matriz,
        "predicciones": predicciones
    }

    return metricas


# ============================================================
# FUNCIÓN DE REGLAS DE NEGOCIO
# ============================================================

def aplicar_reglas_negocio(transaccion, umbral_monto):
    """
    Aplica reglas sencillas de negocio.
    Estas reglas simulan el conocimiento experto del banco.
    """

    reglas_activadas = []

    monto = transaccion["Amount"]
    tiempo = transaccion["Time"]

    # Convertimos el tiempo a una hora aproximada del día.
    hora = int((tiempo % 86400) // 3600)

    if monto >= umbral_monto:
        reglas_activadas.append("Monto inusualmente alto")

    if hora >= 22 or hora < 6:
        reglas_activadas.append("Transacción en horario nocturno")

    return reglas_activadas, hora


# ============================================================
# CARGA DE DATOS
# ============================================================

datos = cargar_dataset()

# Validación básica del dataset.
if "Class" not in datos.columns:
    st.error("El dataset debe tener una columna llamada 'Class'.")
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Menú del sistema")

seccion = st.sidebar.radio(
    "Selecciona una sección:",
    [
        "1. Inicio",
        "2. Análisis del dataset",
        "3. Entrenamiento y evaluación",
        "4. Simulador de transacciones",
        "5. Explicación teórica",
        "6. Conclusiones"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Configuración del modelo")

tamanio_muestra = st.sidebar.slider(
    "Tamaño de muestra para entrenar",
    min_value=20000,
    max_value=len(datos),
    value=min(80000, len(datos)),
    step=10000
)

n_estimators = st.sidebar.slider(
    "Número de árboles del Random Forest",
    min_value=30,
    max_value=200,
    value=80,
    step=10
)

max_depth = st.sidebar.slider(
    "Profundidad máxima de los árboles",
    min_value=3,
    max_value=20,
    value=10,
    step=1
)

umbral_modelo = st.sidebar.slider(
    "Umbral de decisión del modelo",
    min_value=0.05,
    max_value=0.95,
    value=0.42,
    step=0.01
)

umbral_monto = st.sidebar.number_input(
    "Umbral de monto para regla de negocio",
    min_value=100.0,
    max_value=5000.0,
    value=500.0,
    step=50.0
)


# Entrenamos el modelo con la configuración seleccionada.
modelo, X_train, X_test, y_train, y_test, probabilidades, tiempo_entrenamiento = entrenar_modelo(
    datos,
    tamanio_muestra,
    n_estimators,
    max_depth
)

metricas = calcular_metricas(y_test, probabilidades, umbral_modelo)


# ============================================================
# SECCIÓN 1: INICIO
# ============================================================

if seccion == "1. Inicio":

    st.title("💳 Sistema Inteligente de Detección de Fraude Financiero")
    st.subheader("Banco Cotopaxi S.A. | Prototipo con Machine Learning")

    st.write("""
    Este sistema es un prototipo académico para detectar transacciones financieras fraudulentas.
    La idea principal es combinar dos enfoques:
    
    1. **Reglas de negocio**, que representan criterios simples usados por el banco.
    2. **Random Forest**, un modelo de Machine Learning supervisado para clasificar transacciones.
    """)

    st.info("""
    El objetivo no es solamente tener una alta accuracy, sino reducir los falsos negativos.
    En fraude financiero, un falso negativo significa que una transacción fraudulenta fue clasificada como legítima.
    """)

    col1, col2, col3 = st.columns(3)

    total = len(datos)
    fraudes = int(datos["Class"].sum())
    legitimas = total - fraudes
    porcentaje_fraude = (fraudes / total) * 100

    col1.metric("Total de transacciones", f"{total:,}")
    col2.metric("Transacciones fraudulentas", f"{fraudes:,}")
    col3.metric("% de fraude", f"{porcentaje_fraude:.3f}%")

    st.markdown("### ¿Qué problema resuelve?")

    st.write("""
    En un banco real, el sistema debe analizar cada transacción y decidir si:
    
    - Se aprueba.
    - Se envía a revisión manual.
    - Se marca como posible fraude.
    
    El reto principal es que los fraudes son muy pocos en comparación con las transacciones normales.
    Por eso este es un problema de **clasificación binaria con clases desbalanceadas**.
    """)


# ============================================================
# SECCIÓN 2: ANÁLISIS DEL DATASET
# ============================================================

elif seccion == "2. Análisis del dataset":

    st.title("📊 Análisis del dataset")

    st.write("""
    El dataset contiene transacciones de tarjetas de crédito.
    La variable objetivo es **Class**:
    
    - **0** = Transacción legítima.
    - **1** = Transacción fraudulenta.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Primeras filas del dataset")
        st.dataframe(datos.head())

    with col2:
        st.subheader("Información general")
        resumen = pd.DataFrame({
            "Dato": [
                "Filas",
                "Columnas",
                "Valores nulos",
                "Fraudes",
                "Legítimas"
            ],
            "Valor": [
                datos.shape[0],
                datos.shape[1],
                datos.isnull().sum().sum(),
                int(datos["Class"].sum()),
                int((datos["Class"] == 0).sum())
            ]
        })
        st.dataframe(resumen)

    st.markdown("### Desbalance de clases")

    conteo_clases = datos["Class"].value_counts().sort_index()
    etiquetas = ["Legítima (0)", "Fraude (1)"]

    fig, ax = plt.subplots()
    ax.bar(etiquetas, conteo_clases.values)
    ax.set_ylabel("Número de transacciones")
    ax.set_title("Distribución de clases")
    st.pyplot(fig)

    st.warning("""
    Aquí se observa el principal problema del dataset:
    hay muchísimas transacciones legítimas y muy pocos fraudes.
    Por eso la accuracy por sí sola no es suficiente para evaluar el modelo.
    """)

    st.markdown("### Distribución del monto")

    fig2, ax2 = plt.subplots()
    ax2.hist(datos[datos["Class"] == 0]["Amount"], bins=50, alpha=0.6, label="Legítima")
    ax2.hist(datos[datos["Class"] == 1]["Amount"], bins=50, alpha=0.6, label="Fraude")
    ax2.set_xlim(0, 1000)
    ax2.set_xlabel("Monto")
    ax2.set_ylabel("Frecuencia")
    ax2.set_title("Distribución de montos por clase")
    ax2.legend()
    st.pyplot(fig2)

    st.markdown("### Hora aproximada de las transacciones")

    datos_hora = datos.copy()
    datos_hora["Hora"] = ((datos_hora["Time"] % 86400) // 3600).astype(int)

    fraude_por_hora = datos_hora.groupby("Hora")["Class"].mean() * 100

    fig3, ax3 = plt.subplots()
    ax3.bar(fraude_por_hora.index, fraude_por_hora.values)
    ax3.set_xlabel("Hora del día")
    ax3.set_ylabel("% de fraude")
    ax3.set_title("Tasa de fraude por hora aproximada")
    st.pyplot(fig3)


# ============================================================
# SECCIÓN 3: ENTRENAMIENTO Y EVALUACIÓN
# ============================================================

elif seccion == "3. Entrenamiento y evaluación":

    st.title("🤖 Entrenamiento y evaluación del modelo")

    st.write("""
    En esta sección se entrena un modelo **Random Forest Classifier**.
    
    Random Forest funciona construyendo varios árboles de decisión.
    Cada árbol da una predicción y el modelo combina esas predicciones para tomar una decisión final.
    """)

    st.markdown("### Configuración usada")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Muestra usada", f"{tamanio_muestra:,}")
    col2.metric("Árboles", n_estimators)
    col3.metric("Profundidad máxima", max_depth)
    col4.metric("Tiempo entrenamiento", f"{tiempo_entrenamiento:.2f} s")

    st.markdown("### Métricas principales")

    col5, col6, col7, col8 = st.columns(4)

    col5.metric("Accuracy", f"{metricas['accuracy']:.4f}")
    col6.metric("Precision", f"{metricas['precision']:.4f}")
    col7.metric("Recall", f"{metricas['recall']:.4f}")
    col8.metric("F2-score", f"{metricas['f2']:.4f}")

    col9, col10, col11 = st.columns(3)

    col9.metric("F1-score", f"{metricas['f1']:.4f}")
    col10.metric("ROC-AUC", f"{metricas['roc_auc']:.4f}")
    col11.metric("PR-AUC", f"{metricas['pr_auc']:.4f}")

    st.info("""
    En este proyecto, el **recall** y el **F2-score** son muy importantes,
    porque el objetivo principal es detectar la mayor cantidad posible de fraudes.
    """)

    st.markdown("### Matriz de confusión")

    matriz = metricas["matriz"]

    fig_cm, ax_cm = plt.subplots()
    imagen = ax_cm.imshow(matriz)
    ax_cm.set_title("Matriz de confusión")
    ax_cm.set_xlabel("Predicción del modelo")
    ax_cm.set_ylabel("Valor real")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Legítima", "Fraude"])
    ax_cm.set_yticklabels(["Legítima", "Fraude"])

    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, matriz[i, j], ha="center", va="center")

    st.pyplot(fig_cm)

    tn = metricas["tn"]
    fp = metricas["fp"]
    fn = metricas["fn"]
    tp = metricas["tp"]

    st.markdown("### Interpretación de la matriz")

    st.write(f"""
    - **Verdaderos negativos (TN):** {tn} transacciones legítimas clasificadas correctamente.
    - **Falsos positivos (FP):** {fp} transacciones legítimas marcadas como fraude.
    - **Falsos negativos (FN):** {fn} fraudes que el modelo no detectó.
    - **Verdaderos positivos (TP):** {tp} fraudes detectados correctamente.
    """)

    st.warning("""
    En fraude financiero, el falso negativo suele ser el error más grave,
    porque significa que el fraude pasó desapercibido.
    """)

    st.markdown("### Curva ROC")

    fig_roc, ax_roc = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, probabilidades, ax=ax_roc)
    ax_roc.set_title("Curva ROC")
    st.pyplot(fig_roc)

    st.markdown("### Curva Precision-Recall")

    fig_pr, ax_pr = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y_test, probabilidades, ax=ax_pr)
    ax_pr.set_title("Curva Precision-Recall")
    st.pyplot(fig_pr)

    st.markdown("### Importancia de variables")

    importancias = pd.DataFrame({
        "Variable": X_train.columns,
        "Importancia": modelo.feature_importances_
    }).sort_values(by="Importancia", ascending=False).head(10)

    st.dataframe(importancias)

    fig_imp, ax_imp = plt.subplots()
    ax_imp.barh(importancias["Variable"], importancias["Importancia"])
    ax_imp.invert_yaxis()
    ax_imp.set_xlabel("Importancia")
    ax_imp.set_title("Top 10 variables más importantes")
    st.pyplot(fig_imp)

    st.caption("""
    Nota: Las variables V1 a V28 están anonimizadas mediante PCA.
    Por eso no se interpretan directamente como edad, ubicación o comercio.
    """)


# ============================================================
# SECCIÓN 4: SIMULADOR DE TRANSACCIONES
# ============================================================

elif seccion == "4. Simulador de transacciones":

    st.title("🧪 Simulador de transacciones")

    st.write("""
    En esta sección se toma una transacción real del conjunto de prueba
    y el sistema decide si debe aprobarse, revisarse o marcarse como posible fraude.
    """)

    tipo_transaccion = st.radio(
        "Selecciona el tipo de transacción para simular:",
        ["Aleatoria", "Legítima", "Fraudulenta"]
    )

    datos_prueba = X_test.copy()
    datos_prueba["Class_real"] = y_test.values

    if tipo_transaccion == "Legítima":
        posibles = datos_prueba[datos_prueba["Class_real"] == 0]
    elif tipo_transaccion == "Fraudulenta":
        posibles = datos_prueba[datos_prueba["Class_real"] == 1]
    else:
        posibles = datos_prueba

    if len(posibles) == 0:
        st.error("No hay transacciones disponibles de ese tipo en la muestra.")
        st.stop()

    transaccion = posibles.sample(1, random_state=np.random.randint(1, 100000))
    transaccion_sin_clase = transaccion.drop(columns=["Class_real"])

    probabilidad_fraude = modelo.predict_proba(transaccion_sin_clase)[0, 1]
    prediccion_modelo = 1 if probabilidad_fraude >= umbral_modelo else 0

    reglas_activadas, hora = aplicar_reglas_negocio(
        transaccion_sin_clase.iloc[0],
        umbral_monto
    )

    cantidad_reglas = len(reglas_activadas)
    clase_real = int(transaccion["Class_real"].iloc[0])
    monto = float(transaccion_sin_clase["Amount"].iloc[0])

    st.markdown("### Datos principales de la transacción")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Monto", f"${monto:.2f}")
    col2.metric("Hora aprox.", f"{hora}:00")
    col3.metric("Prob. fraude", f"{probabilidad_fraude:.2%}")
    col4.metric("Clase real", "Fraude" if clase_real == 1 else "Legítima")

    st.markdown("### Reglas activadas")

    if reglas_activadas:
        for regla in reglas_activadas:
            st.write(f"- {regla}")
    else:
        st.write("No se activó ninguna regla de negocio.")

    st.markdown("### Decisión del sistema híbrido")

    if prediccion_modelo == 1:
        decision = "🚨 Posible fraude"
        explicacion = "El modelo Random Forest asignó una probabilidad alta de fraude."
        st.error(decision)

    elif cantidad_reglas >= 2:
        decision = "⚠️ Revisión manual"
        explicacion = "Aunque el modelo no marcó fraude directo, se activaron varias reglas de negocio."
        st.warning(decision)

    elif cantidad_reglas == 1 or probabilidad_fraude >= 0.30:
        decision = "⚠️ Revisión manual"
        explicacion = "Existe una señal de riesgo moderada, por lo que se recomienda revisión."
        st.warning(decision)

    else:
        decision = "✅ Transacción aprobada"
        explicacion = "No se detectó un patrón de fraude relevante."
        st.success(decision)

    st.write("**Explicación:**", explicacion)

    st.markdown("### Datos completos de la transacción")

    st.dataframe(transaccion_sin_clase)


# ============================================================
# SECCIÓN 5: EXPLICACIÓN TEÓRICA
# ============================================================

elif seccion == "5. Explicación teórica":

    st.title("📚 Explicación teórica para la defensa")

    st.markdown("## 1. ¿Qué tipo de problema es?")

    st.write("""
    Es un problema de **clasificación binaria**, porque el sistema debe elegir entre dos clases:
    
    - 0 = transacción legítima.
    - 1 = transacción fraudulenta.
    """)

    st.markdown("## 2. ¿Por qué se eligió Random Forest?")

    st.write("""
    Se eligió Random Forest porque:
    
    - Funciona bien con datos numéricos.
    - Puede detectar relaciones no lineales.
    - Reduce el riesgo de depender de un solo árbol de decisión.
    - Permite obtener importancia de variables.
    - Es más fácil de explicar que una red neuronal.
    """)

    st.markdown("## 3. ¿Por qué no basta con accuracy?")

    st.write("""
    Porque el dataset está muy desbalanceado.
    Si casi todas las transacciones son legítimas, un modelo podría decir siempre "legítima"
    y aun así obtener una accuracy muy alta.
    
    Por eso se revisan también precision, recall, F1-score, F2-score, ROC-AUC y PR-AUC.
    """)

    st.markdown("## 4. ¿Qué es precision?")

    st.write("""
    Precision responde:
    
    **De todas las transacciones que el modelo marcó como fraude, ¿cuántas realmente eran fraude?**
    
    Una precision alta ayuda a reducir falsas alarmas.
    """)

    st.markdown("## 5. ¿Qué es recall?")

    st.write("""
    Recall responde:
    
    **De todos los fraudes reales, ¿cuántos logró detectar el modelo?**
    
    En este proyecto es una métrica muy importante porque queremos evitar que el fraude pase desapercibido.
    """)

    st.markdown("## 6. ¿Qué es F2-score?")

    st.write("""
    El F2-score combina precision y recall, pero le da más peso al recall.
    
    Es útil en fraude financiero porque normalmente es más grave dejar pasar un fraude
    que enviar una transacción legítima a revisión manual.
    """)

    st.markdown("## 7. ¿Qué es un falso positivo?")

    st.write("""
    Un falso positivo ocurre cuando una transacción legítima es marcada como fraude.
    
    En un banco esto puede molestar al cliente porque se bloquea o revisa una operación válida.
    """)

    st.markdown("## 8. ¿Qué es un falso negativo?")

    st.write("""
    Un falso negativo ocurre cuando una transacción fraudulenta es clasificada como legítima.
    
    Este es el error más peligroso para el banco, porque el fraude no se detecta.
    """)

    st.markdown("## 9. ¿Por qué usar reglas de negocio + Machine Learning?")

    st.write("""
    Porque las reglas de negocio son fáciles de entender y auditar,
    mientras que Random Forest puede aprender patrones que no son tan evidentes.
    
    Al combinarlos, el sistema se vuelve más completo:
    
    - Las reglas detectan casos evidentes.
    - El modelo detecta patrones ocultos en los datos.
    """)


# ============================================================
# SECCIÓN 6: CONCLUSIONES
# ============================================================

elif seccion == "6. Conclusiones":

    st.title("📝 Conclusiones del prototipo")

    st.write("""
    El prototipo desarrollado permite demostrar cómo un sistema de Machine Learning
    puede apoyar la detección de fraude financiero en un entorno bancario.
    """)

    st.markdown("### Conclusión académica")

    st.success("""
    El modelo híbrido de reglas de negocio más Random Forest representa una solución adecuada
    para el problema de detección de fraude financiero, porque combina criterios explicables
    con la capacidad predictiva del aprendizaje automático. Debido al fuerte desbalance de clases,
    la evaluación no debe basarse únicamente en accuracy, sino principalmente en recall,
    F2-score, matriz de confusión y curvas ROC/Precision-Recall.
    """)

    st.markdown("### Limitaciones")

    st.write("""
    - El dataset usado es público y anonimizado.
    - Las variables V1 a V28 no tienen interpretación directa de negocio.
    - La app es un prototipo académico, no un sistema bancario real en producción.
    - Para producción se requerirían pruebas con datos reales, seguridad, auditoría y monitoreo continuo.
    """)

    st.markdown("### Trabajo futuro")

    st.write("""
    - Integrar datos reales del banco.
    - Agregar explicabilidad con SHAP.
    - Probar otros modelos como XGBoost.
    - Implementar monitoreo de cambios en los patrones de fraude.
    - Crear una API para integración con sistemas bancarios.
    """)