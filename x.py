# qt_probe.py
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
import sys
app = QApplication(sys.argv)
w = QWidget()
w.setWindowTitle("Qt Probe")
lay = QVBoxLayout(w)
lay.addWidget(QLabel("If you see this, Qt is fine."))
w.resize(300, 120)
w.show()
sys.exit(app.exec())
