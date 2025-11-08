import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from collections import deque, Counter
from PIL import Image
import time

# ==============================
# CONFIGURACIÓN
# ==============================
MODEL_PATH = r"C:\Users\Pc\Desktop\Traductor_de_senas\Traductor_de_senas\modelos_abecedario\mejor_modelo_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF_THRESHOLD = 0.85     # Nivel de confianza mínima para aceptar una letra
BUFFER_SIZE = 7           # Frames de suavizado
COOLDOWN = 1.2            # Tiempo mínimo entre capturas de letras (segundos)

CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'T', 'U', 'V', 'W', 'X', 'Y'
]

# ==============================
# CARGA DEL MODELO
# ==============================
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(CLASSES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ==============================
# TRANSFORMACIÓN Y NORMALIZACIÓN
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==============================
# VARIABLES DE ESTADO
# ==============================
pred_buffer = deque(maxlen=BUFFER_SIZE)
letras_detectadas = []
palabras = []
ultima_letra = None
tiempo_ultima_captura = 0
ultima_prediccion_valida = None   # ✅ Para guardar la última letra válida

# ==============================
# FUNCIÓN DE PREDICCIÓN
# ==============================
def predict_frame(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = cv2.equalizeHist(v)
    hsv = cv2.merge([h, s, v])
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        letra = CLASSES[pred.item()]
        return letra, conf.item()

# ==============================
# CAPTURA DE CÁMARA
# ==============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ No se pudo abrir la cámara.")
    exit()

print("✅ Traductor de señas iniciado.")
print("Controles: [ESPACIO] = Guardar letra, [O] = Finalizar palabra, [C] = Limpiar, [ESC] = Salir")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    letra_predicha, conf = predict_frame(frame)
    tiempo_actual = time.time()
    en_cooldown = (tiempo_actual - tiempo_ultima_captura) < COOLDOWN

    # Filtrar la letra 'Q' si aparece sin buena confianza
    if letra_predicha == 'Q' and conf < 0.95:
        letra_predicha = ''
        conf = 0

    # Añadir predicción al buffer solo si supera umbral
    if conf >= CONF_THRESHOLD and not en_cooldown:
        pred_buffer.append(letra_predicha)
    else:
        pred_buffer.append("")

    # Buscar la letra más estable
    if len(pred_buffer) == BUFFER_SIZE and not en_cooldown:
        common = Counter(pred_buffer).most_common(1)[0][0]
        if common != "" and pred_buffer.count(common) > BUFFER_SIZE // 2:
            ultima_prediccion_valida = common   # ✅ Guardar la última letra válida estable
        pred_buffer.clear()

    # ==============================
    # VISUALIZACIÓN EN PANTALLA
    # ==============================
    color = (0, 255, 0) if conf >= CONF_THRESHOLD else (0, 0, 255)
    palabra_actual = ''.join(letras_detectadas) if letras_detectadas else ""
    frase = ' '.join(palabras) if palabras else "[sin palabras]"

    texto_letra = f"Letra: {letra_predicha} ({conf:.2f})" if conf >= CONF_THRESHOLD else "Letra: [---]"
    cv2.putText(frame, texto_letra, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"Palabra: {palabra_actual}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Frase: {frase}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Traductor de Señas - Control Manual", frame)

    # ==============================
    # CONTROLES DEL TECLADO
    # ==============================
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

    elif key == ord(' '):  # ✅ Guardar letra manualmente (barra espaciadora)
        if ultima_prediccion_valida:
            letras_detectadas.append(ultima_prediccion_valida)
            print(f"🆕 Letra guardada manualmente: {ultima_prediccion_valida}")
            tiempo_ultima_captura = tiempo_actual

    elif key == ord('o') or key == ord('O'):  # ✅ Finalizar palabra
        if letras_detectadas:
            palabra = ' '.join(letras_detectadas)
            palabras.append(palabra)
            letras_detectadas.clear()
            print(f"✅ Palabra guardada: {palabra}")
            print(f"📝 Frase: {' '.join(palabras)}")

    elif key in [ord('c'), ord('C')]:
        letras_detectadas.clear()
        palabras.clear()
        print("🧹 Limpieza total")

cap.release()
cv2.destroyAllWindows()

# ==============================
# RESULTADO FINAL
# ==============================
if palabras or letras_detectadas:
    if letras_detectadas:
        palabras.append(''.join(letras_detectadas))
    print("\n" + "="*50)
    print("📝 FRASE FINAL:")
    print(' '.join(palabras))
    print("="*50)
