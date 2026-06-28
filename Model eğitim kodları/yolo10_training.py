from google.colab import drive
drive.mount('/content/drive')

# YOLO ve Roboflow kütüphanelerini kuralım
!pip install -U ultralytics roboflow

from roboflow import Roboflow
from ultralytics import YOLO
import os

# Senin API Key'in ve proje bilgilerin
rf = Roboflow(api_key="LtCT8FpHXUAAeLp5aK5q")
project = rf.workspace("fatmas-workspace-wi2sl").project("driver-monitoring-system-v0mei-zsnm7")
version = project.version(1)
dataset = version.download("yolov10")

print("✅ Veri seti Colab'a indirildi!")

# YOLOv10 Small modeline geçiş yapıyoruz
model = YOLO('yolov10s.pt')

model.train(
    data=os.path.join(dataset.location, "data.yaml"),
    epochs=50,           # Small modeli biraz daha geç öğrenir
    imgsz=640,
    batch=16,             # Eğer Colab bellek hatası verirse 8 yapabilirsin
    device=0,             # Lütfen GPU kullanmayı unutma (T4 GPU seçiliyse 0)

    project='/content/drive/MyDrive/DMS_Projesi',#Sonuçları doğrudan Drive klasörüne yazar
    name='dms_yolo10s',

    # Gelişmiş Eğitim Ayarları
    patience=15,          # Modelin öğrenmesi için biraz daha toleranslı davranıyoruz
    lr0=0.01,             # Öğrenme hızı
    lrf=0.01,             # Son öğrenme hızı çarpanı
    save=True,           # En iyi modeli kayde

    # Augmentation (Telefonun yarım görünmesini çözmek için)
    degrees=15.0,         # Hafif dönüşler
    translate=0.15,       # Daha fazla kaydırma (yarım nesneler için kritik)
    scale=0.5,            # Yakınlaşma/Uzaklaşma
    fliplr=0.5,          # Resmi yatay çevir (sağ/sol el fark etmesin)
    mosaic=1.0,           # Küçük ve uzak nesneleri yakalamak için
    mixup=0.15            # Sınıf karmaşasını çözmeye yardımcı olur
)

print("✅ YOLOv10 eğitimi tamamlandı!")

# En iyi modeli yükle
best_model_path = '/content/drive/MyDrive/DMS_Projesi/dms_yolo10s/weights/best.pt'
model = YOLO(best_model_path)

# Test seti üzerinde modeli çalıştır
metrics = model.val(data=os.path.join(dataset.location, "data.yaml"), split='test')

print(f"Test Seti mAP50: {metrics.box.map50:.4f}")
print(f"Test Seti mAP50-95: {metrics.box.map:.4f}")
