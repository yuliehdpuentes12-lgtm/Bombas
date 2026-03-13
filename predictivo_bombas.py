# ==============================
# MANTENIMIENTO PREDICTIVO IoT
# Red Neuronal para detectar fallos en bombas agrícolas
# ==============================

# Librerías
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ==============================
# 1. Crear Dataset Simulado
# ==============================

np.random.seed(999)
n_samples = 2500

data = {
    'Vibracion_Hz': np.random.uniform(10, 100, n_samples),
    'Temp_Motor_C': np.random.uniform(40, 110, n_samples),
    'Flujo_Agua_Lmin': np.random.uniform(50, 200, n_samples),
    'Corriente_Amp': np.random.uniform(5, 25, n_samples)
}

df = pd.DataFrame(data)

# ==============================
# 2. Crear lógica de fallo
# ==============================

def predecir_fallo(row):

    # Desgaste mecánico o calentamiento
    if row['Vibracion_Hz'] > 80 and row['Temp_Motor_C'] > 95:
        return 1

    # Obstrucción en sistema
    elif row['Corriente_Amp'] > 22 and row['Flujo_Agua_Lmin'] < 70:
        return 1

    else:
        return 0


df['Fallo_Inminente'] = df.apply(predecir_fallo, axis=1)

print("Primeros datos del dataset:")
print(df.head())

# ==============================
# 3. Preprocesamiento
# ==============================

X = df.drop('Fallo_Inminente', axis=1).values
y = df['Fallo_Inminente'].values

# dividir entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# escalar datos
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 4. Crear Red Neuronal
# ==============================

modelo = Sequential()

# capa 1
modelo.add(Dense(16, input_dim=4, activation='relu'))

# capa 2
modelo.add(Dense(8, activation='relu'))

# capa salida
modelo.add(Dense(1, activation='sigmoid'))

# ==============================
# 5. Compilar modelo
# ==============================

modelo.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# ==============================
# 6. Entrenar modelo
# ==============================

historial = modelo.fit(
    X_train_scaled,
    y_train,
    epochs=40,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ==============================
# 7. Evaluación
# ==============================

y_pred_prob = modelo.predict(X_test_scaled)

# convertir probabilidades a 0 o 1
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de Clasificación:")
print(classification_report(
    y_test,
    y_pred,
    target_names=['Normal (0)', 'Fallo (1)']
))

# ==============================
# 8. Guardar modelo
# ==============================

modelo.save('modelo_bombas_iot.h5')

print("\nModelo guardado como: modelo_bombas_iot.h5")