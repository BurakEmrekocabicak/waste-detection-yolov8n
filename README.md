# Atık Tespit

Kameradan veya fotoğraftan **plastik, cam, metal, kâğıt, karton ve genel atık** tespiti yapan Türkçe masaüstü uygulaması. YOLOv8n aynı karedeki nesneleri ayrı kutularla işaretler. Her kutuda malzeme tahmini ve güven puanı görünür.

Model bilgisayarda çalışır. Uygulama görüntüleri bir sunucuya göndermez. Eğitimli [model ağırlıkları](best.pt) projeye dahildir.

## Windows’ta çalıştırma

Python 3.12 ve Git ile PowerShell üzerinden aşağıdaki komutları çalıştırın.

```powershell
git clone https://github.com/BurakEmrekocabicak/atik-tespit.git
cd atik-tespit
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Uyumlu NVIDIA donanımında GPU kullanmak için [PyTorch kurulum seçicisinden](https://pytorch.org/get-started/locally/) sisteminize uygun CUDA paketini seçin. Geliştirme ortamında PyTorch 2.7.1 ve torchvision 0.22.1’in CUDA 12.8 sürümleri kullanıldı. CPU ile de çalışır.

**Görsel yükle** ile bir fotoğraf seçin veya **Kamerayı başlat** düğmesine basın. Birden fazla kamera varsa kamera numarasını değiştirin. Varsayılan güven eşiği %45’tir. Eşiği yükseltmek yanlış alarmları azaltabilir ama bazı nesneleri gizleyebilir. Aynı bölgede birbirine yakın iki sınıf puanı varsa uygulama sonucu “Kararsız” olarak gösterir.

## Model ve değerlendirme

COCO üzerinde önceden eğitilmiş YOLOv8n, 3.461 eğitim görüntüsüyle altı sınıfa uyarlandı. Eğitimde 87 arka plan görüntüsü vardı. 357 doğrulama görüntüsünde 358 etiketli nesne bulunuyordu.

| 68. turdaki doğrulama ölçütü | Sonuç |
| --- | ---: |
| Precision | %86,20 |
| Recall | %86,57 |
| mAP50 | %91,76 |
| mAP50–95 | %83,40 |

En yüksek mAP50–95 değerine 68. turda ulaşıldı. 15 tur boyunca bu değer aşılmayınca eğitim 83. turda durdu. [Tur bazında sonuçları](training/results.csv) ve [veri dağılımını](training/counts.md) inceleyebilirsiniz. Uygulama Full veri grubuyla eğitilen modeli kullanır.

Bu sonuçlar model seçiminde kullanılan doğrulama grubuna aittir. Genel atık sınıfında yalnızca sekiz doğrulama nesnesi vardı. Ayrı bir denemede %45 güven eşiğinde 64 boş arka planın 15’inde yanlış alarm görüldü. Parlak ambalajlar ve üst üste duran nesneler hatalı sınıflandırılabilir.

## Geliştirme

- [app.py](app.py) — PySide6 arayüzü, OpenCV kamera akışı ve Ultralytics çıkarımı.
- [test_app.py](test_app.py) — Arayüz ve tespit davranışları. Kamera testinde taklit kamera kullanılır.
- [training/train.py](training/train.py) — Full deneyinin temel ayarlarıyla kendi veriniz üzerinde eğitim. NVIDIA GPU ve başlangıç için yolov8n.pt gerekir.

```powershell
.\.venv\Scripts\python.exe -m unittest test_app
.\.venv\Scripts\python.exe training/train.py data.yaml
```

Eğitim için YOLO biçiminde kendi veri kümenizi hazırlayın. YAML dosyanızda train ve val yollarını belirtin. Sınıf sırası `[cardboard, glass, metal, paper, plastic, trash]` olmalıdır. Eğitim 640 piksel giriş boyutu, batch 8, AdamW ve 0,0005 başlangıç öğrenme oranıyla yapılandırılmıştır.

Eğitimde TrashNet, Drinking Waste, TACO, Wikimedia ve ek bir görsel arşivinden yararlanıldı. Ham görseller, kişisel fotoğraflar ve özel arşivler dağıtıma dahil değildir. Aynı eğitimi birebir tekrarlamak için özgün veri ayrımları gerekir.

## Lisans

[GNU AGPL v3.0](LICENSE). Ultralytics YOLO ve üçüncü taraf bileşenler kendi lisanslarına tabidir.
