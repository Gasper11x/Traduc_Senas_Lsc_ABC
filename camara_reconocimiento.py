import cv2
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# CONFIGURACIÓN AJUSTABLE
MODEL_PATH = r'C:\Users\raven\Proyecto_de_profundizacion_traduccion _de_senas\Traductor_de_senas\modelos_abecedario\modelo_abecedario.joblib'
CAMERA_INDEX = 0
UMBRAL_CONFIANZA = 0.4  # ← AJUSTA ESTE VALOR AQUÍ

def cargar_modelo():
    try:
        data = joblib.load(MODEL_PATH)
        modelo = data['modelo']
        scaler = data['scaler']
        labels = data['labels']
        print(f"✅ Modelo cargado. Letras: {sorted(labels)}")
        print(f"🎚️  Umbral de confianza: {UMBRAL_CONFIANZA}")
        return modelo, scaler, labels
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        return None, None, None

def preprocesar_frame_mejorado(frame):
    try:
        img_resized = cv2.resize(frame, (64, 64))
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        features = gray.flatten()
        return features / 255.0
    except:
        return None

def reconocimiento_con_umbral_ajustable():
    modelo, scaler, labels = cargar_modelo()
    if modelo is None:
        return
    
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ No se pudo abrir la cámara")
        return
    
    print("🎥 Cámara iniciada. Presiona:")
    print("   'q' - Salir")
    print("   '+' - Aumentar umbral (más estricto)")
    print("   '-' - Disminuir umbral (más permisivo)")
    
    buffer_predicciones = []
    umbral_actual = UMBRAL_CONFIANZA
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Área de interés
        height, width = frame.shape[:2]
        centro_x, centro_y = width // 2, height // 2
        tamaño = 200
        x1, y1 = centro_x - tamaño, centro_y - tamaño
        x2, y2 = centro_x + tamaño, centro_y + tamaño
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Procesar ROI
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            features = preprocesar_frame_mejorado(roi)
            if features is not None:
                features_scaled = scaler.transform([features])
                
                if hasattr(modelo, 'predict_proba'):
                    probabilidades = modelo.predict_proba(features_scaled)[0]
                    indice_pred = np.argmax(probabilidades)
                    confianza = probabilidades[indice_pred]
                    prediccion = modelo.classes_[indice_pred]
                else:
                    prediccion = modelo.predict(features_scaled)[0]
                    confianza = 1.0
                
                # Buffer para suavizar
                buffer_predicciones.append((prediccion, confianza))
                if len(buffer_predicciones) > 15:
                    buffer_predicciones.pop(0)
                
                # Predicción final
                if buffer_predicciones:
                    predicciones = [p[0] for p in buffer_predicciones]
                    confianzas = [p[1] for p in buffer_predicciones]
                    
                    prediccion_final = max(set(predicciones), key=predicciones.count)
                    confianza_promedio = np.mean([confianzas[i] for i, p in enumerate(predicciones) if p == prediccion_final])
                    
                    # Aplicar umbral
                    if confianza_promedio > umbral_actual:
                        texto = f"Letra: {prediccion_final} ({confianza_promedio:.2f})"
                        color = (0, 255, 0)  # Verde: seguro
                    else:
                        texto = f"Letra: ? ({confianza_promedio:.2f})"
                        color = (0, 0, 255)  # Rojo: no seguro
                    
                    # Mostrar resultado
                    cv2.rectangle(frame, (10, 10), (400, 60), (0, 0, 0), -1)
                    cv2.putText(frame, texto, (20, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Mostrar umbral actual
        cv2.putText(frame, f"Umbral: {umbral_actual:.2f} (+/-)", (width - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.putText(frame, "Presiona 'q' para salir", (10, height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Reconocimiento de Señas - Umbral Ajustable', frame)
        
        # Controles de teclado
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+'):  # Aumentar umbral (más estricto)
            umbral_actual = min(0.9, umbral_actual + 0.05)
            print(f"📈 Umbral aumentado: {umbral_actual:.2f}")
        elif key == ord('-'):  # Disminuir umbral (más permisivo)
            umbral_actual = max(0.1, umbral_actual - 0.05)
            print(f"📉 Umbral disminuido: {umbral_actual:.2f}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    reconocimiento_con_umbral_ajustable()