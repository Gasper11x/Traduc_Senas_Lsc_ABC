import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time
from collections import deque, Counter
import mediapipe as mp

# ==============================
# CONFIGURACIÓN GENERAL
# ==============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = r"C:\Users\Pc\Desktop\Traductor_de_senas\Traductor_de_senas\modelos_abecedario\mejor_modelo_resnet18.pth"
CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'T', 'U', 'V', 'W', 'X', 'Y'
]

# ==============================
# INICIALIZACIÓN MEDIAPIPE
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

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
# TRANSFORMACIÓN DE IMAGEN
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==============================
# PARÁMETROS DE CONTROL
# ==============================
CONF_THRESHOLD = 0.85
BUFFER_SIZE = 7
TIEMPO_ESTABILIDAD = 4.0  # segundos con la misma letra
TIEMPO_INACTIVIDAD = 10.0  # segundos sin detección para limpiar

# ==============================
# VARIABLES DE ESTADO
# ==============================
pred_buffer = deque(maxlen=BUFFER_SIZE)
letras_detectadas = []
palabras = []
letra_estable = None
tiempo_inicio_estabilidad = None
tiempo_ultima_letra = time.time()
tiempo_ultima_deteccion = time.time()

# ==============================
# FUNCIÓN DE DETECCIÓN DE MANO
# ==============================
def detectar_mano(frame):
    """
    Detecta si hay una mano en el frame usando MediaPipe
    Retorna True si detecta mano, False si no
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        # Opcionalmente dibujar los landmarks de la mano
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        return True
    return False

# ==============================
# FUNCIÓN DE PREDICCIÓN
# ==============================
def predict_frame(frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        return CLASSES[pred.item()], conf.item()

# ==============================
# CAPTURA DE CÁMARA
# ==============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ No se pudo abrir la cámara.")
    exit()

print("✅ Traductor de señas iniciado.")
print("Controles: [O] Finalizar palabra | [C] Limpiar todo | [ESC] Salir")

# ==============================
# BUCLE PRINCIPAL
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    tiempo_actual = time.time()

    # PRIMERO: Detectar si hay mano
    hay_mano = detectar_mano(frame)
    
    # SEGUNDO: Solo predecir si hay mano
    if hay_mano:
        letra_predicha, conf = predict_frame(frame)
        if conf >= CONF_THRESHOLD:
            pred_buffer.append(letra_predicha)
            tiempo_ultima_deteccion = tiempo_actual
        else:
            pred_buffer.append("")
    else:
        # No hay mano, limpiar buffer
        pred_buffer.append("")
        letra_predicha = None
        conf = 0.0

    # Determinar letra estable
    if len(pred_buffer) == BUFFER_SIZE:
        common = Counter(pred_buffer).most_common(1)[0][0]

        if common != "":
            if letra_estable != common:
                letra_estable = common
                tiempo_inicio_estabilidad = tiempo_actual
            else:
                if tiempo_actual - tiempo_inicio_estabilidad >= TIEMPO_ESTABILIDAD:
                    letras_detectadas.append(letra_estable)
                    print(f"✅ Letra confirmada: {letra_estable}")
                    letra_estable = None
                    tiempo_inicio_estabilidad = None
                    pred_buffer.clear()
                    tiempo_ultima_letra = tiempo_actual
        else:
            letra_estable = None
            tiempo_inicio_estabilidad = None

    # Limpiar si hay inactividad prolongada
    if tiempo_actual - tiempo_ultima_deteccion > TIEMPO_INACTIVIDAD and letras_detectadas:
        print("⚠️ 10 segundos sin detección. Limpiando texto.")
        letras_detectadas.clear()
        palabras.clear()
        pred_buffer.clear()
        letra_estable = None
        tiempo_inicio_estabilidad = None
        tiempo_ultima_deteccion = tiempo_actual

    # ==============================
    # VISUALIZACIÓN
    # ==============================
    palabra_actual = ''.join(letras_detectadas)
    frase = ' '.join(palabras) if palabras else ""

    # Mostrar estado de detección de mano
    if not hay_mano:
        texto_letra = "⚠️ Sin mano detectada"
        color = (0, 165, 255)  # Naranja
    elif letra_predicha and conf >= CONF_THRESHOLD:
        texto_letra = f"Letra: {letra_predicha} ({conf:.2f})"
        color = (0, 255, 0)  # Verde
    else:
        texto_letra = "Letra: --"
        color = (0, 0, 255)  # Rojo

    cv2.putText(frame, texto_letra, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"Palabra: {palabra_actual}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Frase: {frase}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if letra_estable:
        cv2.putText(frame, f"⏳ Estable: {letra_estable}", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Traductor de Señas - Mateo", frame)

    # ==============================
    # CONTROLES
    # ==============================
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key in [ord('o'), ord('O')]:
        if letras_detectadas:
            palabra = ''.join(letras_detectadas)
            palabras.append(palabra)
            letras_detectadas.clear()
            print(f"✅ Palabra guardada: {palabra}")
            print(f"📝 Frase: {' '.join(palabras)}")
    elif key in [ord('c'), ord('C')]:
        letras_detectadas.clear()
        palabras.clear()
        pred_buffer.clear()
        letra_estable = None
        print("🧹 Limpieza total")

# ==============================
# LIBERACIÓN DE RECURSOS
# ==============================
cap.release()
cv2.destroyAllWindows()
hands.close()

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