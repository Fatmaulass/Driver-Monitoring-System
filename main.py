"""
DMS - Sürücü İzleme Sistemi (Driver Monitoring System)
Gelişmiş Arayüz v2.0
─────────────────────────────────────────────────────
Özellikler:
  • EAR (Göz Boyut Oranı) tabanlı uyku tespiti
  • Gerçek zamanlı EAR grafiği
  • Renk kodlu uyarı sistemi (Normal / Uyarı / Tehlike)
  • Göz kırpma sayacı
  • YOLO kutu görselleştirmesi (köşe imleri + renkli etiket)
  • Uyarı kayıt günlüğü
  • Sistem durum paneli
  • R tuşu ile sayaçları sıfırlama
"""

import cv2
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO
from collections import deque

try:
    import torch
    _has_torch = True
except Exception:
    _has_torch = False

# ════════════════════════════════════════════════════════════
# YAPILANDIRMA
# ════════════════════════════════════════════════════════════
MODEL_PATH      = "face_landmarker.task"
YOLO_MODEL_PATH = "best.pt"

# EAR Eşik Değerleri
EAR_THRESHOLD   = 0.22   # Altında göz kapalı sayılır
DROWSY_FRAMES   = 20     # Kaç kare art arda kapalı → Tehlike
WARN_FRAMES     = 10     # Kaç kare art arda kapalı → Uyarı

# MAR (Ağız) - Esneme tespiti
MAR_THRESHOLD   = 0.55

# MediaPipe Landmark İndeksleri
LEFT_EYE_IDX    = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX   = [33,  160, 158, 133, 153, 144]
MOUTH_IDX       = [61, 291, 17, 0]     # sol, sağ, alt, üst
FACE_OVAL_IDX   = [10, 338, 297, 332, 284, 251, 389, 356, 454,
                   323, 361, 288, 397, 365, 379, 378, 400, 377,
                   152, 148, 176, 149, 150, 136, 172, 58,  132,
                   93,  234, 127, 162, 21,  54,  103, 67,  109]

# BGR Renkler
C_GREEN  = (50,  210,  60)
C_YELLOW = (0,   210, 220)
C_RED    = (30,   30, 230)
C_ORANGE = (0,   140, 255)
C_BLUE   = (220, 130,  50)
C_WHITE  = (255, 255, 255)
C_GRAY   = (150, 150, 150)
C_DARK   = (18,   18,  18)

ALERT_COLOR = {
    "NORMAL":  C_GREEN,
    "WARNING": C_YELLOW,
    "DANGER":  C_RED,
}
ALERT_LABEL = {
    "NORMAL":  "  NORMAL  ",
    "WARNING": "  UYARI: Uyku Belirtisi  ",
    "DANGER":  "  TEHLIKE: SURUCUCU UYUKLUYOR!  ",
}

# ════════════════════════════════════════════════════════════
# YARDIMCI ÇİZİM FONKSİYONLARI
# ════════════════════════════════════════════════════════════

def overlay_rect(frame, x1, y1, x2, y2, color, alpha=0.78):
    """Yarı saydam dikdörtgen."""
    roi = frame[y1:y2, x1:x2]
    bg  = np.full(roi.shape, color, dtype=np.uint8)
    cv2.addWeighted(bg, alpha, roi, 1 - alpha, 0, roi)
    frame[y1:y2, x1:x2] = roi


def border_rect(frame, x1, y1, x2, y2, color, thickness=1):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)


def text(frame, msg, pos, scale=0.52, color=C_WHITE, bold=False):
    """Gölgeli metin."""
    t = 2 if bold else 1
    x, y = pos
    cv2.putText(frame, msg, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), t + 1, cv2.LINE_AA)
    cv2.putText(frame, msg, (x, y),     cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, t, cv2.LINE_AA)


def divider(frame, x1, y, x2, color=(70, 70, 70)):
    cv2.line(frame, (x1, y), (x2, y), color, 1)


def corner_box(frame, x1, y1, x2, y2, color, length=18, thick=3):
    """Köşe imleri ile tespit kutusu."""
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                              (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, thick)
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, thick)


def eye_contour(frame, landmarks, idx, w, h, color):
    """Göz konturunu çiz."""
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idx]
    for i in range(len(pts)):
        cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], color, 1, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 2, color, -1, cv2.LINE_AA)


def ear_bar(frame, value, label, x, y, bar_w=110):
    """EAR değeri için yatay ilerleme çubuğu."""
    ratio      = min(value / 0.4, 1.0)
    fill_color = C_GREEN if value >= EAR_THRESHOLD else C_RED
    cv2.rectangle(frame, (x, y), (x + bar_w, y + 11), (55, 55, 55), -1)
    cv2.rectangle(frame, (x, y), (x + int(bar_w * ratio), y + 11), fill_color, -1)
    tx = x + int(bar_w * (EAR_THRESHOLD / 0.4))
    cv2.line(frame, (tx, y - 2), (tx, y + 13), C_YELLOW, 1)
    text(frame, f"{label}: {value:.2f}", (x, y - 5), scale=0.40, color=C_GRAY)


def ear_graph(frame, history, x, y, gw, gh):
    """Son 60 kare için EAR grafiği."""
    cv2.rectangle(frame, (x, y), (x + gw, y + gh), (40, 40, 40), -1)
    border_rect(frame, x, y, x + gw, y + gh, (70, 70, 70))
    text(frame, "EAR Grafigi", (x, y - 5), scale=0.38, color=(110, 110, 110))
    ty = y + gh - int(gh * (EAR_THRESHOLD / 0.4))
    cv2.line(frame, (x, ty), (x + gw, ty), C_YELLOW, 1)
    if len(history) > 1:
        hist = list(history)
        for i in range(1, len(hist)):
            px0 = x + int((i - 1) * gw / 60)
            px1 = x + int(i       * gw / 60)
            py0 = y + gh - int(min(hist[i - 1] / 0.4, 1.0) * gh)
            py1 = y + gh - int(min(hist[i]     / 0.4, 1.0) * gh)
            clr = C_RED if hist[i] < EAR_THRESHOLD else C_GREEN
            cv2.line(frame, (px0, py0), (px1, py1), clr, 1, cv2.LINE_AA)


def drowsy_meter(frame, counter, max_frames, x, y, bar_w=110):
    """Uyku seviyesi ölçer."""
    ratio = min(counter / max_frames, 1.0)
    r = int(255 * ratio)
    g = int(255 * (1 - ratio))
    meter_color = (0, g, r)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + 13), (55, 55, 55), -1)
    cv2.rectangle(frame, (x, y), (x + int(bar_w * ratio), y + 13), meter_color, -1)
    text(frame, f"Uyku Seviyesi: %{int(ratio * 100)}",
         (x, y - 5), scale=0.40, color=C_GRAY)


# ════════════════════════════════════════════════════════════
# HESAPLAMA FONKSİYONLARI
# ════════════════════════════════════════════════════════════

def calc_ear(landmarks, idx, w, h):
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in idx]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def calc_mar(landmarks, idx, w, h):
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in idx]
    vert  = np.linalg.norm(pts[2] - pts[3])
    horiz = np.linalg.norm(pts[0] - pts[1])
    return vert / (horiz + 1e-6)


# ════════════════════════════════════════════════════════════
# MODEL YÜKLEMESİ
# ════════════════════════════════════════════════════════════

print("─" * 50)
print("  DMS - Sürücü İzleme Sistemi başlatılıyor...")
print("─" * 50)

# Cihaz tespiti (CPU / GPU)
device = None
if _has_torch:
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Cihaz: {device}")
        if device.type == "cuda":
            print("  CUDA destekli GPU bulundu. YOLO GPU'ya taşınacak (mümkünse).")
    except Exception:
        device = None
        print("  Torch bulundu ancak CUDA sorgulamada hata alindi; CPU kullaniliyor.")
else:
    print("  Torch yüklü değil veya erişilemiyor; CPU kullanılacak.")

face_landmarker = None
try:
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
    print("  ✅ MediaPipe FaceLandmarker yüklendi.")
except Exception as e:
    print(f"  ❌ MediaPipe yüklenemedi: {e}")

yolo_model = None
try:
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print("  ✅ YOLO modeli yüklendi.")
    if _has_torch and device is not None and device.type == "cuda":
        try:
            yolo_model.to(device)
            print("  ✅ YOLO GPU'ya taşındı.")
        except Exception as e:
            print(f"  ⚠️ YOLO GPU'ya taşınamadı: {e}")
except Exception as e:
    print(f"  ❌ YOLO yüklenemedi: {e}")

print("─" * 50)
print("  Kontroller: Q / ESC → Çıkış  |  R → Sıfırla")
print("─" * 50)

# ════════════════════════════════════════════════════════════
# KAMERA
# ════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ════════════════════════════════════════════════════════════
# DURUM DEĞİŞKENLERİ
# ════════════════════════════════════════════════════════════
ear_counter      = 0
blink_count      = 0
yawn_count       = 0
yawn_active      = False
alert_state      = "NORMAL"
face_detected    = False
last_alert_time  = 0.0
prev_time        = time.time()
distraction_active = False

ear_history  = deque(maxlen=60)
fps_history  = deque(maxlen=30)
alert_log    = deque(maxlen=5)
distraction_count = 0

# ════════════════════════════════════════════════════════════
# ANA DÖNGÜ
# ════════════════════════════════════════════════════════════

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # ── FPS ─────────────────────────────────────────────────
    now       = time.time()
    fps       = 1.0 / (now - prev_time + 1e-6)
    prev_time = now
    fps_history.append(fps)
    avg_fps   = sum(fps_history) / len(fps_history)

    # ── YOLO Tespiti ─────────────────────────────────────────
    detections = []
    if yolo_model:
        results = yolo_model(frame, conf=0.5, verbose=False)
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                xyxy   = box.xyxy[0].cpu().numpy().astype(int)
                label  = yolo_model.names[cls_id]
                detections.append((label, conf, xyxy))

    display = frame.copy()

    # ── YOLO Kutuları ────────────────────────────────────────
    for label, conf, (x1, y1, x2, y2) in detections:
        lbl_lower = label.lower()
        if any(k in lbl_lower for k in ["drowsy", "sleep", "uyku"]):
            box_color = C_RED
        elif any(k in lbl_lower for k in ["phone", "distract", "yawn", "esne"]):
            box_color = C_ORANGE
        else:
            box_color = C_BLUE

        corner_box(display, x1, y1, x2, y2, box_color)

        lbl_txt = f"{label}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        overlay_rect(display, x1, max(0, y1 - th - 10),
                     x1 + tw + 10, y1, box_color, alpha=0.85)
        text(display, lbl_txt, (x1 + 5, y1 - 4), scale=0.52, color=C_WHITE, bold=True)

    # ── MediaPipe Yüz Tespiti ────────────────────────────────
    ear_l = ear_r = avg_ear = None
    mar_val = 0.0

    if face_landmarker:
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = face_landmarker.detect(mp_img)

        if res.face_landmarks:
            face_detected = True
            lm = res.face_landmarks[0]

            ear_l   = calc_ear(lm, LEFT_EYE_IDX,  w, h)
            ear_r   = calc_ear(lm, RIGHT_EYE_IDX, w, h)
            avg_ear = (ear_l + ear_r) / 2.0
            mar_val = calc_mar(lm, MOUTH_IDX, w, h)
            ear_history.append(avg_ear)

            # ── Baş/Yüz yönü (sağa/sola) tespiti → dikkat dağınıklığı
            try:
                face_xs = [lm[idx].x * w for idx in FACE_OVAL_IDX]
                face_min_x = min(face_xs)
                face_max_x = max(face_xs)
                face_cx = (face_min_x + face_max_x) / 2.0
                face_w_px = max(face_max_x - face_min_x, 1.0)

                left_eye_cx = sum([lm[i].x * w for i in LEFT_EYE_IDX]) / len(LEFT_EYE_IDX)
                right_eye_cx = sum([lm[i].x * w for i in RIGHT_EYE_IDX]) / len(RIGHT_EYE_IDX)
                eye_mid_x = (left_eye_cx + right_eye_cx) / 2.0

                head_offset = (eye_mid_x - face_cx) / face_w_px
                # Eğer baş orta eksenden %15'ten fazla sapmışsa dikkat dağınıklığı
                HEAD_TURN_THRESHOLD = 0.15
                distracted = abs(head_offset) > HEAD_TURN_THRESHOLD
            except Exception:
                distracted = False
                head_offset = 0.0

            # Uyku sayacı
            if avg_ear < EAR_THRESHOLD:
                ear_counter += 1
            else:
                if WARN_FRAMES // 2 < ear_counter < DROWSY_FRAMES:
                    blink_count += 1
                ear_counter = 0

            # Esneme tespiti
            if mar_val > MAR_THRESHOLD:
                if not yawn_active:
                    yawn_active = True
                    yawn_count += 1
                    alert_log.appendleft(
                        (time.strftime("%H:%M:%S"), "Esneme tespit edildi"))
            else:
                yawn_active = False

            # Uyarı durumu
            if ear_counter >= DROWSY_FRAMES:
                new_state = "DANGER"
            elif ear_counter >= WARN_FRAMES:
                new_state = "WARNING"
            else:
                new_state = "NORMAL"

            # Dikkat dağınıklığı uyarısı (sağa/sola bakma)
            if distracted:
                side = 'SAG' if head_offset > 0 else 'SOL'
                if not distraction_active:
                    distraction_count += 1
                    alert_log.appendleft((time.strftime("%H:%M:%S"), f"Dikkat daginikligi: {side}"))
                    distraction_active = True
                # ekran üzerine göster
                tx = int(face_cx - 80)
                ty = int(min([lm[i].y * h for i in FACE_OVAL_IDX]) - 10)
                overlay_rect(display, max(0, tx), max(0, ty - 24), min(w, tx + 170), ty + 8, (40, 40, 40), alpha=0.8)
                text(display, f"DIKKAT: {side}", (max(2, tx + 6), max(12, ty - 6)), scale=0.55, color=C_ORANGE, bold=True)
            else:
                distraction_active = False

            if new_state != "NORMAL" and new_state != alert_state:
                if now - last_alert_time > 3.0:
                    alert_log.appendleft(
                        (time.strftime("%H:%M:%S"),
                         "Uyku tespiti!" if new_state == "DANGER"
                         else "Uyku belirtisi"))
                    last_alert_time = now
            alert_state = new_state

            # Göz konturları
            lc = C_RED   if ear_l < EAR_THRESHOLD else C_GREEN
            rc = C_RED   if ear_r < EAR_THRESHOLD else C_GREEN
            eye_contour(display, lm, LEFT_EYE_IDX,  w, h, lc)
            eye_contour(display, lm, RIGHT_EYE_IDX, w, h, rc)

            # Yüz dış sınırı
            outline_color = ALERT_COLOR[alert_state]
            for idx in FACE_OVAL_IDX:
                cx = int(lm[idx].x * w)
                cy = int(lm[idx].y * h)
                cv2.circle(display, (cx, cy), 1, outline_color, -1)

        else:
            face_detected = False
            if alert_state != "DANGER":
                alert_state = "WARNING"
            if now - last_alert_time > 5.0:
                alert_log.appendleft(
                    (time.strftime("%H:%M:%S"), "Yuz tespit edilemedi"))
                last_alert_time = now

    # ════════════════════════════════════════════════════════
    # ── SOL PANEL: Ana Dashboard (fixed layout) ──────────────
    # ════════════════════════════════════════════════════════
    PX, PY, PW, PH = 10, 10, 240, 370
    overlay_rect(display, PX, PY, PX + PW, PY + PH, C_DARK, alpha=0.82)
    border_rect(display, PX, PY, PX + PW, PY + PH, (65, 65, 65))

    # Title and top divider
    text(display, "DMS KONTROL", (PX + 12, PY + 22), scale=0.65, color=C_WHITE, bold=True)
    divider(display, PX + 8, PY + 36, PX + PW - 8)

    # System stats (FPS / Time)
    text(display, f"FPS: {avg_fps:4.1f}", (PX + 12, PY + 52), scale=0.50, color=C_GREEN)
    text(display, time.strftime("%H:%M:%S"), (PX + PW - 80, PY + 52), scale=0.50, color=C_GRAY)

    # Face / counters (stacked with clear spacing)
    info_y = PY + 76
    text(display, "Yuz:", (PX + 12, info_y), scale=0.48, color=C_GRAY)
    f_txt = "Tespit Edildi" if face_detected else "YOK"
    f_clr = C_GREEN if face_detected else C_RED
    text(display, f_txt, (PX + 70, info_y), scale=0.48, color=f_clr)

    text(display, f"Kirpma: {blink_count}", (PX + 12, info_y + 22), scale=0.48, color=C_GRAY)
    text(display, f"Esneme: {yawn_count}", (PX + 12, info_y + 44), scale=0.48, color=C_GRAY)
    text(display, f"Dikkat: {distraction_count}", (PX + 12, info_y + 66), scale=0.42, color=C_ORANGE)

    # Divider before EAR section
    divider(display, PX + 8, info_y + 78, PX + PW - 8)

    # EAR section (placed below)
    if avg_ear is not None:
        section_x = PX + 12
        section_y = info_y + 96
        text(display, "Goz Boyut Orani (EAR):", (section_x, section_y), scale=0.42, color=(130, 130, 130))

        # Sol ear bar 
        ear_bar(display, ear_l, "Sol", section_x, section_y + 20, bar_w=120)
       
        # Sag ear bar 
        ear_bar(display, ear_r, "Sag", section_x, section_y + 48, bar_w=120)
        
        # Daha belirgin ayırıcı
        divider(display, PX + 8, section_y + 76, PX + PW - 8)

        # Drowsy meter (genişletilmiş)
        drowsy_meter(display, ear_counter, DROWSY_FRAMES, section_x, section_y + 96, bar_w=PW - 36)

        # Ear history graph (daha geniş ve kısa yükseklik)
        ear_graph(display, ear_history, section_x, section_y + 130, PW - 24, 40)

        divider(display, PX + 8, PY + 299, PX + PW - 8)
        text(display, f"YOLO Tespit: {len(detections)}",
            (PX + 12, PY + 360), scale=0.45, color=C_GRAY)

    # ════════════════════════════════════════════════════════
    # ── ÜST ORTA: Uyarı Banner'ı ────────────────────────────
    # ════════════════════════════════════════════════════════
    a_color = ALERT_COLOR[alert_state]
    a_label = ALERT_LABEL[alert_state]

    BW = 360
    BH = 44
    BX = (w - BW) // 2
    BY = 10

    show_banner = alert_state != "DANGER" or (int(now * 3) % 2 == 0)

    if show_banner:
        overlay_rect(display, BX, BY, BX + BW, BY + BH, a_color, alpha=0.88)
        border_rect(display,  BX, BY, BX + BW, BY + BH, a_color, 2)
        (tw, _), _ = cv2.getTextSize(a_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(display, a_label,
                    ((w - tw) // 2 + 1, BY + 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, a_label,
                    ((w - tw) // 2, BY + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_WHITE, 2, cv2.LINE_AA)

    dot_x = BX - 16
    dot_y = BY + BH // 2
    cv2.circle(display, (dot_x, dot_y), 7, a_color, -1, cv2.LINE_AA)
    if alert_state == "DANGER" and int(now * 3) % 2 == 0:
        cv2.circle(display, (dot_x, dot_y), 12, a_color, 2, cv2.LINE_AA)

    # ════════════════════════════════════════════════════════
    # ── SAĞ ÜST: Sistem Durumu ───────────────────────────────
    # ════════════════════════════════════════════════════════
    SX = w - 200
    SY = 10
    SW = 190
    SH = 85

    overlay_rect(display, SX, SY, SX + SW, SY + SH, C_DARK, alpha=0.80)
    border_rect(display,  SX, SY, SX + SW, SY + SH, (65, 65, 65))

    text(display, "SISTEMLER", (SX + 8, SY + 16), scale=0.44, color=C_GRAY)
    divider(display, SX + 4, SY + 22, SX + SW - 4)

    mp_ok   = face_landmarker is not None
    yolo_ok = yolo_model      is not None

    text(display,
         f"{'OK' if mp_ok   else 'HATA'}  MediaPipe",
         (SX + 8, SY + 42),
         scale=0.48, color=C_GREEN if mp_ok   else C_RED)
    text(display,
         f"{'OK' if yolo_ok else 'HATA'}  YOLO ({YOLO_MODEL_PATH})",
         (SX + 8, SY + 66),
         scale=0.45, color=C_GREEN if yolo_ok else C_RED)

    # ════════════════════════════════════════════════════════
    # ── SAĞ ALT: Uyarı Kayıt Günlüğü ────────────────────────
    # ════════════════════════════════════════════════════════
    LX = w - 295
    LY = h - 140
    LW = 285
    LH = 130

    overlay_rect(display, LX, LY, LX + LW, LY + LH, C_DARK, alpha=0.80)
    border_rect(display,  LX, LY, LX + LW, LY + LH, (65, 65, 65))

    text(display, "UYARI KAYDI", (LX + 8, LY + 16), scale=0.44, color=C_GRAY)
    divider(display, LX + 4, LY + 22, LX + LW - 4)

    if not alert_log:
        text(display, "Kayit yok", (LX + 10, LY + 42), scale=0.42, color=(80, 80, 80))
    else:
        for i, (ts, msg) in enumerate(list(alert_log)[:4]):
            clr = C_RED if "Uyku" in msg else (C_ORANGE if "Esneme" in msg else C_YELLOW)
            text(display, f"{ts}", (LX + 8, LY + 38 + i * 22),
                 scale=0.37, color=(110, 110, 110))
            text(display, msg,    (LX + 70, LY + 38 + i * 22),
                 scale=0.38, color=clr)

    # ════════════════════════════════════════════════════════
    # ── SOL ALT: YOLO Tespit Listesi ─────────────────────────
    # ════════════════════════════════════════════════════════
    if detections:
        DX, DY = 10, h - 30 - len(detections) * 22 - 10
        DW = 200
        DH = len(detections) * 22 + 30

        overlay_rect(display, DX, DY, DX + DW, DY + DH, C_DARK, alpha=0.78)
        border_rect(display,  DX, DY, DX + DW, DY + DH, (65, 65, 65))
        text(display, "TESPITLER", (DX + 8, DY + 16), scale= 0.44, color=C_GRAY)
        divider(display, DX + 4, DY + 22, DX + DW - 4)

        for i, (lbl, conf, _) in enumerate(detections):
            lbl_lower = lbl.lower()
            if any(k in lbl_lower for k in ["drowsy", "sleep", "uyku"]):
                tc = C_RED
            elif any(k in lbl_lower for k in ["phone", "yawn"]):
                tc = C_ORANGE
            else:
                tc = C_BLUE
            text(display, f"• {lbl:<14} {conf:.0%}",
                 (DX + 8, DY + 38 + i * 22), scale=0.42, color=tc)

    # ── Kontrol İpuçları ─────────────────────────────────────
    hint = "[Q/ESC] Cikis  |  [R] Sifirla"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    text(display, hint, ((w - hw) // 2, h - 8), scale=0.38, color=(70, 70, 70))

    # ── Göster ───────────────────────────────────────────────
    cv2.imshow("DMS - Surucucu Izleme Sistemi v2.0", display)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):
        break
    elif key == ord('r'):
        ear_counter  = 0
        blink_count  = 0
        yawn_count   = 0
        yawn_active  = False
        alert_state  = "NORMAL"
        alert_log.clear()
        ear_history.clear()
        print("🔄 Tüm sayaçlar sıfırlandı.")

# ════════════════════════════════════════════════════════════
# TEMİZLE
# ════════════════════════════════════════════════════════════
cap.release()
cv2.destroyAllWindows()
print("✅ DMS kapatıldı.")