import joblib
import numpy as np

# Cargar modelo
MODEL_PATH = r'C:\Users\Pc\Desktop\Traductor_de_senas\Traductor_de_senas\modelos_abecedario\modelo_abecedario.joblib'

try:
    data = joblib.load(MODEL_PATH)
    modelo = data['modelo']
    labels = data['labels']
    scaler = data['scaler']
    
    print("✅ MODELO CARGADO EXITOSAMENTE")
    print(f"🔤 Letras que reconoce: {sorted(labels)}")
    print(f"📊 Cantidad de letras: {len(labels)}")
    print(f"🤖 Tipo de modelo: {type(modelo).__name__}")
    
    # Verificar si es un modelo de una sola clase
    if len(labels) == 1:
        print("❌ PROBLEMA: El modelo solo tiene 1 clase:", labels[0])
        print("   Esto significa que solo fue entrenado con una letra")
    else:
        print("✅ El modelo tiene múltiples clases")
        
except Exception as e:
    print(f"❌ Error: {e}")