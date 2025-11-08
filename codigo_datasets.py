# CONFIGURACIÓN CORREGIDA PARA MINÚSCULAS
import os
import cv2
import numpy as np
import pandas as pd
import joblib
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# RUTAS CORRECTAS
PROYECTO_PATH = r'C:\Users\Pc\Desktop\Traductor_de_senas\Traductor_de_senas'
DATASET_PATH = os.path.join(PROYECTO_PATH, 'datasets')
DATA_DIR = os.path.join(PROYECTO_PATH, 'data_lsc_abecedario')
MODEL_DIR = os.path.join(PROYECTO_PATH, 'modelos_abecedario')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ABECEDARIO EN MINÚSCULAS
LETRAS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']

print(f"📁 Dataset: {DATASET_PATH}")
print(f"🔤 Letras: {LETRAS}")

# FUNCIÓN PARA EXTRAER CARACTERÍSTICAS (SIN MEDIAPIPE)
def extract_features_simple(image):
    """Extrae características simples de la imagen"""
    try:
        # Redimensionar a tamaño fijo
        img_resized = cv2.resize(image, (64, 64))
        
        # Convertir a escala de grises
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        
        # Aplanar la imagen a vector 1D
        features = gray.flatten()
        
        # Normalizar valores entre 0 y 1
        features = features / 255.0
        
        return features
    except Exception as e:
        print(f"❌ Error en extracción: {e}")
        return None

# EXPLORAR DATASET
def explorar_dataset():
    """Muestra la estructura detallada del dataset"""
    print(f"\n🔍 Explorando: {DATASET_PATH}")
    
    if not os.path.exists(DATASET_PATH):
        print("❌ La carpeta del dataset no existe")
        return
    
    # Verificar carpetas de letras
    carpetas_letras = []
    for item in os.listdir(DATASET_PATH):
        item_path = os.path.join(DATASET_PATH, item)
        if os.path.isdir(item_path) and item.lower() in LETRAS:
            carpetas_letras.append(item)
    
    print(f"📂 Carpetas de letras encontradas: {len(carpetas_letras)}")
    for carpeta in sorted(carpetas_letras):
        carpeta_path = os.path.join(DATASET_PATH, carpeta)
        imagenes = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            imagenes.extend(glob(os.path.join(carpeta_path, ext)))
        
        print(f"   📁 {carpeta}: {len(imagenes)} imágenes")

# PROCESAR DATASET CORREGIDO
def procesar_dataset_corregido():
    """Procesa el dataset con la estructura de carpetas en minúsculas"""
    print(f"\n📸 Procesando dataset en: {DATASET_PATH}")
    
    if not os.path.exists(DATASET_PATH):
        print("❌ La carpeta del dataset no existe")
        return
    
    for letra in LETRAS:
        print(f"\n🔤 Procesando letra: {letra}")
        
        # Buscar la carpeta de la letra (puede estar en minúscula o mayúscula)
        carpeta_letra = None
        for item in os.listdir(DATASET_PATH):
            if os.path.isdir(os.path.join(DATASET_PATH, item)) and item.lower() == letra:
                carpeta_letra = item
                break
        
        if not carpeta_letra:
            print(f"   ❌ No se encontró carpeta para la letra {letra}")
            continue
        
        carpeta_path = os.path.join(DATASET_PATH, carpeta_letra)
        print(f"   📂 Carpeta: {carpeta_path}")
        
        # Buscar imágenes en la carpeta
        extensiones = ['*.jpg', '*.jpeg', '*.png']
        imagenes = []
        for ext in extensiones:
            imagenes.extend(glob(os.path.join(carpeta_path, ext)))
        
        if not imagenes:
            print(f"   ❌ No se encontraron imágenes en {carpeta_letra}")
            continue
        
        print(f"   📸 Encontradas {len(imagenes)} imágenes")
        
        all_rows = []
        CSV_SALIDA = os.path.join(DATA_DIR, f'dataset_{letra}.csv')
        
        for i, img_path in enumerate(imagenes):
            try:
                # Leer imagen
                image = cv2.imread(img_path)
                if image is None:
                    print(f"   ⚠️ No se pudo leer: {os.path.basename(img_path)}")
                    continue
                
                # Extraer características
                features = extract_features_simple(image)
                if features is None:
                    continue
                
                # Agregar etiqueta (en mayúscula para consistencia)
                row = np.append(features, letra.upper())
                all_rows.append(row)
                
                if (i + 1) % 10 == 0:
                    print(f"   ✅ Procesadas {i + 1}/{len(imagenes)} imágenes...")
                    
            except Exception as e:
                print(f"   ❌ Error procesando {os.path.basename(img_path)}: {e}")
                continue
        
        # Guardar datos
        if all_rows:
            feat_len = len(all_rows[0]) - 1
            cols = [f'pixel_{i}' for i in range(feat_len)] + ['label']
            df = pd.DataFrame(all_rows, columns=cols)
            
            # Si ya existe, combinar
            if os.path.exists(CSV_SALIDA):
                try:
                    df_prev = pd.read_csv(CSV_SALIDA)
                    df = pd.concat([df_prev, df], ignore_index=True)
                except:
                    pass
            
            df.to_csv(CSV_SALIDA, index=False)
            print(f"   💾 {letra.upper()}: {len(df)} muestras guardadas")
        else:
            print(f"   ❌ {letra.upper()}: No se procesaron imágenes")

# ENTRENAR MODELO
def entrenar_modelo():
    """Entrena el modelo con los datos procesados"""
    archivos = glob(os.path.join(DATA_DIR, 'dataset_*.csv'))
    
    if not archivos:
        print("❌ No hay datos procesados. Ejecuta 'Procesar imágenes' primero.")
        return
    
    print("📊 Cargando datos...")
    dfs = []
    for archivo in archivos:
        try:
            df_temp = pd.read_csv(archivo)
            dfs.append(df_temp)
            letra = os.path.basename(archivo).replace('dataset_', '').replace('.csv', '')
            print(f"   📂 {letra}: {len(df_temp)} muestras")
        except Exception as e:
            print(f"   ❌ Error leyendo {archivo}: {e}")
            continue
    
    if not dfs:
        print("❌ No se pudieron cargar los archivos CSV")
        return
    
    df = pd.concat(dfs, ignore_index=True)
    X = df.drop('label', axis=1).values
    y = df['label'].values

    print(f"\n📈 Datos totales: {len(X)} muestras")
    print(f"🔤 Letras: {sorted(np.unique(y))}")
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Escalar datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar modelo
    print("🎯 Entrenando Random Forest...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train_scaled, y_train)
    
    # Evaluar
    y_pred = clf.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n📊 Precisión: {accuracy:.2%}")
    print('\n📝 Reporte de Clasificación:')
    print(classification_report(y_test, y_pred))
    
    # Guardar modelo
    modelo_path = os.path.join(MODEL_DIR, 'modelo_abecedario.joblib')
    joblib.dump({
        'modelo': clf,
        'scaler': scaler,
        'labels': sorted(np.unique(y))
    }, modelo_path)
    
    print(f"💾 Modelo guardado en: {modelo_path}")

# MENÚ PRINCIPAL
def main():
    while True:
        print("\n" + "="*60)
        print("🎯 PROCESADOR DE ABECEDARIO LSC (CARPETAS MINÚSCULAS)")
        print("="*60)
        print("1. 🔍 Explorar estructura del dataset")
        print("2. 📸 Procesar imágenes (desde carpetas)")
        print("3. 🎯 Entrenar modelo")
        print("4. 🚪 Salir")
        
        opcion = input("\nSelecciona una opción (1-4): ")
        
        if opcion == '1':
            explorar_dataset()
        elif opcion == '2':
            procesar_dataset_corregido()
        elif opcion == '3':
            entrenar_modelo()
        elif opcion == '4':
            print("👋 ¡Hasta luego!")
            break
        else:
            print("❌ Opción no válida")

# EJECUTAR
if __name__ == "__main__":
    main()