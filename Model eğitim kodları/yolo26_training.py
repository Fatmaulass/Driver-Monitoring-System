from google.colab import drive
drive.mount('/content/drive')
# YOLO ve Roboflow kütüphanelerini kuralım
!pip uninstall -y ultralytics roboflow
!pip install -U ultralytics roboflow
from roboflow import Roboflow

# Senin API Key'in ve proje bilgilerin
rf = Roboflow(api_key="LtCT8FpHXUAAeLp5aK5q")
project = rf.workspace("fatmas-workspace-wi2sl").project("driver-monitoring-system-v0mei-zsnm7")
version = project.version(1)
dataset = version.download("yolov11") # v11 veya v8 formatı en stabilidir

print("✅ Veri seti Colab'a indirildi!")
from ultralytics import YOLO
import os

# YOLOv26 Small modeline geçiş yapıyoruz
model = YOLO('yolo26s.pt')

model.train(
    data=os.path.join(dataset.location, "data.yaml"),
    epochs=50,           # Small modeli biraz daha geç öğrenir
    imgsz=640,
    batch=16,             # Eğer Colab bellek hatası verirse 8 yapabilirsin
    device=0,             # Lütfen GPU kullanmayı unutma (T4 GPU seçiliyse 0)

    project='/content/drive/MyDrive/DMS_Projesi',#Sonuçları doğrudan Drive klasörüne yazar
    name='dms_v26_small_model',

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
from ultralytics import YOLO
import os
from roboflow import Roboflow # Import Roboflow

# Re-initialize Roboflow project to get dataset variable
rf = Roboflow(api_key="LtCT8FpHXUAAeLp5aK5q")
project = rf.workspace("fatmas-workspace-wi2sl").project("driver-monitoring-system-v0mei-zsnm7")
version = project.version(1)
dataset = version.download("yolov11") # v11 veya v8 formatı en stabilidir

# En iyi modeli yükle (Drive yoluna göre güncelle)
best_model_path = '/content/drive/MyDrive/DMS_Projesi/dms_v26_small_model-2/weights/best.pt'
model = YOLO(best_model_path)

# Test seti üzerinde modeli çalıştır
# 'data.yaml' dosyasının doğru yolunu belirtmeliyiz
metrics = model.val(data=os.path.join(dataset.location, "data.yaml"), split='test')

print(f"Test Seti mAP50: {metrics.results_dict['metrics/mAP50(B)']}")