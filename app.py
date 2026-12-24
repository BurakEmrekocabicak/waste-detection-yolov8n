import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".config")
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                               QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget, QMessageBox)

TITLE = "Atık Sınıflandırma Projesi v2"

DEFAULT_THRESHOLD = 45
MIN_THRESHOLD = 10
LABELS = {
    "cardboard": ("Karton", "#ffbc77"), "glass": ("Cam", "#63e6ae"),
    "metal": ("Metal", "#bfcaff"), "paper": ("Kağıt", "#76d8ff"),
    "plastic": ("Plastik", "#ffe477"), "trash": ("Genel atık", "#ff9dae")
}


def merge_predictions(boxes):
    # Compare competing classes before applying the user's display threshold.
    kept = []
    for box in sorted(boxes, key=lambda b: b[-1], reverse=True):
        x, y, r, b, name, score = box
        for i, (u, v, s, t, winner, best) in enumerate(kept):
            overlap = max(0, min(r, s)-max(x, u)) * max(0, min(b, t)-max(y, v))
            union = (r-x)*(b-y) + (s-u)*(t-v) - overlap
            if overlap < .7 * union:
                continue
            if isinstance(winner, str) and winner != name and best-score <= .05:
                kept[i] = (u, v, s, t, (winner, name, score), best)
            break
        else:
            kept.append(box)
    return kept


def description(name, score):
    if isinstance(name, tuple):
        first, second, other = name
        return f"{LABELS[first][0]} %{score*100:.0f} / {LABELS[second][0]} %{other*100:.0f}"
    return f"{LABELS[name][0]}  %{score*100:.0f}"


def annotate(frame, boxes):
    h, w = frame.shape[:2]
    image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy()
    painter = QPainter(image)
    font = QFont("Segoe UI", weight=QFont.Bold)
    font.setPixelSize(max(12, round(max(w, h) / 42)))
    painter.setFont(font)
    metrics = painter.fontMetrics()
    for x, y, right, bottom, name, score in boxes:
        color = "#ffcf88" if isinstance(name, tuple) else LABELS[name][1]
        text = description(name, score)
        painter.setPen(QPen(QColor(color), max(2, w/260)))
        painter.drawRect(QRectF(x, y, right-x, bottom-y))
        width, height = metrics.horizontalAdvance(text)+14, metrics.height()+6
        tag = QRectF(max(0, min(x, w-width)), max(0, y-height), width, height)
        painter.fillRect(tag, QColor(color))
        painter.setPen(QColor("#102328"))
        painter.drawText(tag, Qt.AlignCenter, text)
    painter.end()
    return image


class Detector(QThread):
    weights = ROOT / "best.pt"
    result = Signal(object, list, str)
    error = Signal(str)
    model = None
    path = None
    camera_index = 0

    def predict(self, frame):
        # Covered cameras and uniform backgrounds can trigger a full-frame cardboard box.
        if cv2.meanStdDev(frame)[1].max() < 3:
            return []
        result = self.model.predict(frame, conf=MIN_THRESHOLD/100, imgsz=640, verbose=False)[0]
        return [(x, y, r, b, result.names[int(cls)], score)
                for x, y, r, b, score, cls in result.boxes.data.cpu().tolist()]

    def run(self):
        capture = None
        try:
            if self.model is None:
                if not self.weights.is_file():
                    raise FileNotFoundError("Model bulunamadı. best.pt dosyasını kontrol edin.")
                from ultralytics import YOLO
                self.model = YOLO(self.weights)
                if set(self.model.names.values()) != set(LABELS):
                    self.model = None
                    raise ValueError("Model sınıfları uyumsuz.")
            if self.path:
                frame = cv2.imdecode(np.fromfile(self.path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Görsel okunamadı. Başka bir JPG veya PNG seçin.")
                boxes = self.predict(frame)
                self.result.emit(frame, boxes, "Görsel")
                return
            capture = cv2.VideoCapture(self.camera_index)
            if not capture.isOpened():
                raise RuntimeError("Kamera açılamadı. Başka bir kamera numarası deneyin veya görsel yükleyin.")
            start, count, status = perf_counter(), 0, "Canlı"
            while not self.isInterruptionRequested():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Kamera bağlantısı kesildi.")
                boxes = self.predict(frame)
                count += 1
                elapsed = perf_counter()-start
                if elapsed >= 1:
                    status = f"Canlı   •   {count/elapsed:.1f} FPS"
                    start, count = perf_counter(), 0
                self.result.emit(frame, boxes, status)
        except cv2.error:
            self.error.emit("Görüntü işlenemedi. Kamera veya görseli kontrol edin.")
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if capture is not None:
                capture.release()


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1080, 700)
        self.setMinimumSize(780, 520)
        self.worker = Detector(self)
        self.worker.result.connect(self.show_result)
        self.worker.error.connect(self.failure)
        self.worker.finished.connect(self.finished)
        self.setStyleSheet("""
            QWidget {background:#0b171b; color:#ecf6f5; font:16px 'Segoe UI'}
            #title {font-size:28px; font-weight:700}
            #status {color:#77e4bb; font-weight:600}
            #screen {background:#12252a; color:#bbd1d1; border-radius:18px}
            QPushButton {background:#233a42; border-radius:10px; padding:13px 22px; font-weight:600}
            QPushButton:hover {background:#34525b}
            QPushButton#start {background:#71e4b7; color:#102522}
            QPushButton:disabled {color:#98aaad}
            QPushButton:focus {border:2px solid white}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 25, 30, 25)
        layout.setSpacing(20)
        top = QHBoxLayout()
        layout.addLayout(top)
        title = QLabel(TITLE)
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch()
        self.threshold = QSpinBox()
        self.threshold.setRange(MIN_THRESHOLD, 100)
        self.threshold.setValue(DEFAULT_THRESHOLD)
        self.threshold.setPrefix("Güven eşiği  %")
        self.threshold.setAccessibleName("Güven eşiği, yüzde")
        self.threshold.setToolTip("Eşiği düşürmek daha fazla yanlış tespit gösterebilir.")
        self.threshold.valueChanged.connect(self.refresh)
        top.addWidget(self.threshold)
        top.addSpacing(16)
        self.status = QLabel("Hazır")
        self.status.setMinimumWidth(160)
        self.status.setObjectName("status")
        self.status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.status)
        body = QHBoxLayout()
        body.setSpacing(24)
        layout.addLayout(body, 1)
        self.screen = QLabel("Kamerayı başlatın veya bir görsel yükleyin.")
        self.screen.setObjectName("screen")
        self.screen.setAlignment(Qt.AlignCenter)
        self.screen.setWordWrap(True)
        self.screen.setTextFormat(Qt.PlainText)
        self.screen.setMinimumSize(1, 1)
        self.screen.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        body.addWidget(self.screen, 1)
        self.panel = QLabel()
        self.panel.setFixedWidth(210)
        self.panel.setAlignment(Qt.AlignTop)
        body.addWidget(self.panel)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.camera = QPushButton("Kamerayı başlat")
        self.camera.setObjectName("start")
        self.camera.clicked.connect(self.toggle)
        self.upload = QPushButton("Görsel yükle")
        self.upload.clicked.connect(self.choose)
        self.index = QSpinBox()
        self.index.setPrefix("Kamera ")
        self.index.setAccessibleName("Kamera numarası")
        self.index.setToolTip("Dahili kamera genellikle 0, USB kamera 1 olur.")
        footer.addWidget(self.index)
        footer.addWidget(self.camera)
        footer.addWidget(self.upload)
        footer.addStretch()
        developers = QPushButton("Geliştiriciler")
        developers.clicked.connect(self.show_developers)
        footer.addWidget(developers)
        self.image = None
        self.frame = None
        self.summary([])

    def show_developers(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Geliştiriciler")
        dialog.setText("Burak Emre Kocabıçak\n"
                       "Ahmet Şamil Şahin\n"
                       "Furkan Orhan Çiyitoğlu")
        dialog.exec()

    def summary(self, boxes):
        rows = [f"<h3>Tespitler ({len(boxes)})</h3>"]
        for name, (label, color) in LABELS.items():
            scores = [b[-1] for b in boxes if b[-2] == name]
            value = f"{len(scores)} ×  %{max(scores)*100:.0f}" if scores else "—"
            rows.append(f'<p><font color="{color}">●</font>  {label} &nbsp; {value}</p>')
        rows.append("<small>Adet ve en yüksek güven</small>")
        uncertain = [b for b in boxes if isinstance(b[-2], tuple)]
        if uncertain:
            rows.append(f'<p style="color:#ffcf88">Kararsız ({len(uncertain)})<br>{description(*uncertain[0][-2:])}</p>')
        self.panel.setText("".join(rows))

    def show_result(self, frame, boxes, status):
        self.frame = frame
        self.candidates = merge_predictions(boxes)
        self.status.setText(status)
        self.refresh()

    def refresh(self):
        if self.frame is None:
            return
        boxes = [b for b in self.candidates if b[-1] >= self.threshold.value()/100]
        self.image = annotate(self.frame, boxes)
        self.summary(boxes)
        if not boxes:
            message = "Atık tespit edilemedi."
            if self.candidates:
                *_, name, score = max(self.candidates, key=lambda b: b[-1])
                percent = f"{score*100:.1f}".replace(".", ",")
                message = "Eşik altında" if score >= DEFAULT_THRESHOLD/100 else "Düşük güvenli tahmin"
                if isinstance(name, tuple):
                    message = "Kararsız · Eşik altında<br>" + description(name, score)
                else:
                    message += f"<br>Olası tür: {LABELS[name][0]} (%{percent})"
            self.panel.setText(self.panel.text() + f'<p style="color:#ffcf88">{message}</p>')
        self.render_image()

    def render_image(self):
        if self.image is not None:
            self.screen.setPixmap(QPixmap.fromImage(self.image).scaled(
                self.screen.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.render_image()

    def failure(self, message):
        self.status.setText("Hata")
        self.frame = None
        self.image = None
        self.screen.setText(message)
        self.summary([])

    def start(self, path=None):
        self.frame = None
        self.image = None
        self.summary([])
        self.screen.setText("Görüntü hazırlanıyor…")
        self.status.setText("Yükleniyor")
        self.worker.path = path
        self.worker.camera_index = self.index.value()
        self.index.setEnabled(False)
        self.upload.setEnabled(False)
        self.camera.setEnabled(not path)
        if not path:
            self.camera.setText("Kamerayı durdur")
        self.worker.start()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Görsel seç", str(Path.home()), "Görseller (*.jpg *.jpeg *.png)")
        if path:
            self.start(path)

    def toggle(self):
        if self.worker.isRunning():
            self.camera.setEnabled(False)
            self.worker.requestInterruption()
        else:
            self.start()

    def finished(self):
        self.index.setEnabled(True)
        self.upload.setEnabled(True)
        self.camera.setEnabled(True)
        self.camera.setText("Kamerayı başlat")
        if not self.worker.path and self.status.text() != "Hata":
            self.status.setText("Durduruldu")

    def closeEvent(self, event):
        self.worker.requestInterruption()
        self.worker.wait()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
