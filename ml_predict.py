import sys
import cv2
import os
import json
import numpy as np
import onnxruntime as ort
from PySide6.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QMessageBox
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap


MODEL_PATH = "model/total_new_model_gondoni.onnx"
CLASSES_PATH = "model/class_indices.json"
IMG_SIZE = (224, 224)

# Загружаем классы
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_indices = json.load(f)
classes = [cls for cls, _ in sorted(class_indices.items(), key=lambda x: x[1])]


# === Поток камеры ===
class CameraThread(QThread):
    frame_signal = Signal(object)

    def __init__(self, camera_index=0):
        super().__init__()
        self.cap = cv2.VideoCapture(camera_index)
        self.running = True

        self.w, self.h = 250, 250
        self.x, self.y = 200, 120
        self.draw_rectangle = False

        if not self.cap.isOpened():
            print("⚠️ Не удалось открыть камеру!")

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                if self.draw_rectangle:
                    cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), (0, 255, 0), 2)
                self.frame_signal.emit(frame)
            else:
                print("⚠️ Не удалось получить кадр с камеры.")
                break

        self.cap.release()

    def stop(self):
        self.running = False
        self.cap.release()


# === Главное окно ===
class FaceApp(QWidget):
    def __init__(self, username):
        super().__init__()
        self.setWindowTitle("ECO Scan")
        self.resize(1200, 800)

        # === Интерфейс ===
        self.label = QLabel("Camera")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(800, 600)
        self.label.setStyleSheet("background-color: black;")

        self.btn_start = QPushButton("Start")
        self.btn_ml = QPushButton("ML Predict")
        self.btn_quit = QPushButton("Quit")

        layout = QVBoxLayout()
        layout.addWidget(self.label, stretch=1)
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_ml)
        layout.addWidget(self.btn_quit)
        self.setLayout(layout)

        # === Модель ===
        print("🔄 Загружаем модель...")
        self.ort_session = ort.InferenceSession(MODEL_PATH)
        print("✅ Модель загружена успешно!")

        self.ml_label_text = "Определение..."
        self.current_frame = None

        # === Поток камеры ===
        self.thread = CameraThread(camera_index=0)
        self.thread.frame_signal.connect(self.update_frame)
        self.thread.start()

        # === Сигналы кнопок ===
        self.btn_start.clicked.connect(self.enable_rectangle)
        self.btn_ml.clicked.connect(self.run_ml)
        self.btn_quit.clicked.connect(self.close_app)

    def enable_rectangle(self):
        self.thread.draw_rectangle = True
        self.btn_start.setEnabled(False)

    def update_frame(self, frame):
        self.current_frame = frame
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label.setPixmap(scaled_pixmap)

    def run_ml(self):
        if self.current_frame is None:
            QMessageBox.warning(self, "Warning", "No frame available for prediction.")
            return

        frame = self.current_frame.copy()
        x, y, w, h = self.thread.x, self.thread.y, self.thread.w, self.thread.h
        roi = frame[y:y + h, x:x + w]

        if roi.size == 0:
            QMessageBox.warning(self, "Warning", "The selected area is empty.")
            return

        # === Предобработка ===
        roi_resized = cv2.resize(roi, IMG_SIZE)
        roi_normalized = roi_resized.astype(np.float32) / 255.0
        roi_expanded = np.expand_dims(roi_normalized, axis=0)

        # === Предсказание через ONNX ===
        input_name = self.ort_session.get_inputs()[0].name
        outputs = self.ort_session.run(None, {input_name: roi_expanded})
        predictions = outputs[0][0]

        predicted_index = np.argmax(predictions)
        predicted_class = classes[predicted_index]
        confidence = predictions[predicted_index]

        self.ml_label_text = f"Prediction: {predicted_class} ({confidence * 100:.2f}%)"
        QMessageBox.information(self, "ML Prediction", self.ml_label_text)

    def close_app(self):
        self.thread.stop()
        self.close()


# === Точка входа ===
if __name__ == "__main__":
    username = input("Введите ваше имя пользователя: ")
    app = QApplication(sys.argv)
    window = FaceApp(username)
    window.showMaximized()
    sys.exit(app.exec())
