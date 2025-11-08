import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import mediapipe as mp
import time

# ==============================
# CONFIGURACIÓN
# ==============================
MODEL_PATH = r"C:\Users\Pc\Desktop\Traductor_de_senas\Traductor_de_senas\modelos_abecedario\mejor_modelo_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF_THRESHOLD = 0.85      # Confianza mínima para aceptar una letra
STABLE_TIME = 4.0          # Segundos que una letra debe mantenerse estable
NO_HAND_TIMEOUT = 3.5      # Segundos sin mano para guardar palabra
CLEAR_TIMEOUT = 10.0       # Segundos sin mano para limpiar todo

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
# TRANSFORMACIÓN
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==============================
# MEDIAPIPE HANDS
# ==============================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5)

# ==============================
# VARIABLES DE ESTADO
# ==============================
ultima_prediccion = None
tiempo_inicio_pred = 0
ultima_det_mano = time.time()
tiempo_ultima_letra = time.time()
letras_detectadas = []
palabras = []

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

print("✅ Traductor de señas automático iniciado.")
print("Controles: [C] = limpiar todo | [Supr] = borrar última letra | [ESC] = salir")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    letra_predicha = ""
    conf = 0.0
    mano_detectada = False

    # ==============================
    # DETECCIÓN DE MANO
    # ==============================
    if result.multi_hand_landmarks:
        mano_detectada = True
        ultima_det_mano = time.time()

        # Extraer región de interés (ROI)
        h, w, _ = frame.shape
        x_min = int(min([lm.x for lm in result.multi_hand_landmarks[0].landmark]) * w)
        y_min = int(min([lm.y for lm in result.multi_hand_landmarks[0].landmark]) * h)
        x_max = int(max([lm.x for lm in result.multi_hand_landmarks[0].landmark]) * w)
        y_max = int(max([lm.y for lm in result.multi_hand_landmarks[0].landmark]) * h)

        # Expandir un poco la caja
        margen = 40
        x_min = max(0, x_min - margen)
        y_min = max(0, y_min - margen)
        x_max = min(w, x_max + margen)
        y_max = min(h, y_max + margen)

        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size > 0:
            letra_predicha, conf = predict_frame(roi)
            tiempo_ultima_letra = time.time()  # reinicia contador de limpieza

    # ==============================
    # LÓGICA DE CAPTURA AUTOMÁTICA
    # ==============================
    if mano_detectada and conf >= CONF_THRESHOLD:
        if letra_predicha == ultima_prediccion:
            if time.time() - tiempo_inicio_pred >= STABLE_TIME:
                letras_detectadas.append(letra_predicha)
                print(f"🆕 Letra capturada: {letra_predicha}")
                ultima_prediccion = None
                tiempo_inicio_pred = 0
        else:
            ultima_prediccion = letra_predicha
            tiempo_inicio_pred = time.time()

    elif not mano_detectada:
        # Si no hay mano por un tiempo, guardar palabra
        if (time.time() - ultima_det_mano) > NO_HAND_TIMEOUT and letras_detectadas:
            palabra = ''.join(letras_detectadas)
            palabras.append(palabra)
            letras_detectadas.clear()
            print(f"✅ Palabra guardada automáticamente: {palabra}")

        # Si pasan más de 10 segundos sin actividad, limpiar todo
        if (time.time() - tiempo_ultima_letra) > CLEAR_TIMEOUT and (palabras or letras_detectadas):
            print("⚠️ 10 segundos sin detección. Limpiando todo.")
            letras_detectadas.clear()
            palabras.clear()
            ultima_prediccion = None
            tiempo_inicio_pred = 0
            tiempo_ultima_letra = time.time()

    # ==============================
    # VISUALIZACIÓN EN PANTALLA
    # ==============================
    color = (0, 255, 0) if mano_detectada else (0, 0, 255)
    palabra_actual = ''.join(letras_detectadas)
    frase = ' '.join(palabras) if palabras else ""

    texto_letra = f"Letra: {letra_predicha} ({conf:.2f})" if mano_detectada else "Letra: [sin mano]"
    cv2.putText(frame, texto_letra, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"Palabra: {palabra_actual}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Frase: {frase}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if mano_detectada:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Traductor Automático de Señas", frame)

    # ==============================
    # CONTROLES DEL TECLADO
    # ==============================
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key in [ord('c'), ord('C')]:
        letras_detectadas.clear()
        palabras.clear()
        print("🧹 Limpieza manual ejecutada")
    elif key == 46:  # Tecla Supr/Delete
        if letras_detectadas:
            letra_eliminada = letras_detectadas.pop()
            print(f"❌ Letra eliminada: {letra_eliminada}")
        else:
            print("⚠️ No hay letras para eliminar")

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