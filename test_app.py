import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
from unittest.mock import patch
import numpy as np
from PySide6.QtGui import QFontDatabase
from app import QApplication, Window, ROOT, merge_predictions


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication([])
        for font in ("segoeui", "segoeuib"):
            QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{font}.ttf")

    def setUp(self):
        self.window = Window()
        self.window.worker.model = object()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()

    def finish(self):
        self.assertTrue(self.window.worker.wait(5000))
        self.app.processEvents()
        self.assertTrue(self.window.upload.isEnabled())

    def test_upload(self):
        boxes = [(5, 8, 100, 120, "paper", .95), (130, 50, 200, 150, "glass", .83)]
        with patch.object(self.window.worker, "predict", return_value=boxes):
            tmp = TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            path = Path(tmp.name) / "sample.png"
            path.write_bytes(cv2.imencode(".png", np.zeros((360, 640, 3), np.uint8))[1].tobytes())
            self.window.start(str(path))
            self.finish()
        self.assertEqual(self.window.status.text(), "Görsel")
        self.assertIn("Tespitler (2)", self.window.panel.text())
        self.assertFalse(self.window.image.isNull())
        self.window.start(str(ROOT / "app.py"))
        self.finish()
        self.assertEqual(self.window.status.text(), "Hata")
        self.assertIsNone(self.window.image)

    def test_uniform_frames(self):
        for value in (0, 128, 255):
            self.assertEqual(self.window.worker.predict(np.full((480, 640, 3), value, np.uint8)), [])

    def test_competing_labels(self):
        frame = np.zeros((835, 470, 3), np.uint8)
        boxes = [(0, 0, 350, 575, "glass", .31), (1, 0, 353, 589, "paper", .33)]
        self.window.show_result(frame, boxes, "Görsel")
        for threshold in (29, 32, 45, 29):
            self.window.threshold.setValue(threshold)
            panel = self.window.panel.text()
            self.assertIn("Kararsız", panel)
            self.assertIn("Kağıt %33 / Cam %31", panel)
            self.assertIn(f"Tespitler ({int(threshold <= 33)})", panel)
        strong = (0, 0, 350, 575, "glass", .89)
        separate = (260, 0, 469, 600, "metal", .67)
        self.assertEqual(merge_predictions(boxes + [strong, separate]), [strong, separate])

    def test_threshold(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        self.window.show_result(frame, [(10, 10, 200, 400, "glass", .346)], "Görsel")
        self.assertIn("Cam (%34,6)", self.window.panel.text())
        self.assertIn("Tespitler (0)", self.window.panel.text())
        self.window.threshold.setValue(30)
        self.assertIn("Tespitler (1)", self.window.panel.text())
        self.assertNotIn("Düşük güven", self.window.panel.text())
        self.window.threshold.setValue(45)
        self.assertIn("Düşük güven", self.window.panel.text())
        self.window.show_result(frame, [], "Canlı")
        self.assertIn("Atık tespit edilemedi", self.window.panel.text())

    @patch("app.cv2.VideoCapture")
    def test_camera(self, camera):
        capture = camera.return_value
        capture.isOpened.return_value = False
        self.window.toggle()
        self.finish()
        self.assertIn("Kamera açılamadı", self.window.screen.text())
        capture.release.assert_called_once()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, np.zeros((480, 640, 3), np.uint8))

        def stop_after_frame(frame):
            self.window.worker.requestInterruption()
            return []

        with patch.object(self.window.worker, "predict", side_effect=stop_after_frame):
            self.window.toggle()
            self.finish()
        self.assertEqual(self.window.status.text(), "Durduruldu")
        self.assertIn("Tespitler (0)", self.window.panel.text())
        self.assertEqual(capture.release.call_count, 2)


if __name__ == "__main__":
    unittest.main()
