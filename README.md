Bu proje, sürücü güvenliğini artırmak ve trafik kazalarını minimuma indirmek amacıyla geliştirilmiş yapay zeka tabanlı bir Sürücü İzleme Sistemidir (Driver Monitoring System). Proje kapsamında, araç içi kamera görüntülerinden sürücünün yüzü, gözleri ve genel hareketleri gerçek zamanlı olarak analiz edilmektedir.  
🌟 Temel Özellikler (Core Features):
Çoklu Davranış Tespiti: Sistem; Güvenli Sürüş, Dikkat Dağınıklığı, İçecek İçme, Yemek Yeme, Telefon Kullanımı, Emniyet Kemeri İhlali ve Sigara İçme olmak üzere toplam 8 farklı durumu eş zamanlı tespit edebilir.  
Mikro-Uyku ve Yorgunluk Analizi: OpenCV ile yüz nirengi noktaları (Facial Landmarks) tespit edilerek Göz Kırpma Oranı (EAR) ve Esneme Sıklığı (MAR) metrikleri matematiksel olarak hesaplanır.  
Yüksek Başarım ve Hız: Model, YOLOv26s mimarisi ile test setinde 0.939 mAP50 doğruluğa ulaşırken, YOLOv8s modeliyle kare başına 9.7 ms işlem hızı (gerçek zamanlı akış) sunmaktadır.
🛠️ Teknoloji Yığını (Tech Stack)
Derin Öğrenme Modelleri: Ultralytics (YOLOv8, YOLOv9, YOLOv10, YOLOv11, YOLOv12, YOLOv26)  
Görüntü İşleme: OpenCV 
Veri Seti Yönetimi: Roboflow (Data Augmentation: Mosaic, Mixup)
Geliştirme Ortamı: Python, Visual Studio Code, Google Colab (NVIDIA Tesla T4 GPU)
