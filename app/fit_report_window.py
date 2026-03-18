import numpy as np

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton, QPlainTextEdit,
    QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy, QSplitter, QFileDialog
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from PyQt5.QtPrintSupport import QPrintDialog, QPrinter

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class FitReportWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Fit Report")
        self.resize(1100, 700)

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # =========================
        # TOP AREA (~30%)
        # =========================
        top_frame = QFrame()
        top_frame.setFrameShape(QFrame.Box)
        top_frame.setStyleSheet("background-color: rgb(153, 153, 153);")

        top_layout = QHBoxLayout(top_frame)
        top_layout.setContentsMargins(8, 8, 8, 8)
        top_layout.setSpacing(12)

        # LEFT: method + date/time in one box
        self.method_box = QFrame()
        self.method_box.setFrameShape(QFrame.Box)
        self.method_box.setStyleSheet("background-color: rgb(255,255,255);")
        self.method_box.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.method_box.setMaximumWidth(320)   # probaj 280, 300 ili 320

        method_layout = QVBoxLayout(self.method_box)
        method_layout.setContentsMargins(8, 8, 8, 8)
        method_layout.setSpacing(6)

        self.method_label = QLabel()
        self.method_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.method_label.setStyleSheet("color: purple;")
        self.method_label.setFont(QFont("Arial", 10))
        self.method_label.setWordWrap(True)
        method_layout.addWidget(self.method_label)

        # RIGHT: buttons (fixed size)
        self.button_box = QFrame()
        self.button_box.setFrameShape(QFrame.Box)
        self.button_box.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.button_box.setStyleSheet("""
            QFrame {
                background-color: rgb(153, 153, 153);
            }
            QPushButton {
                background-color: rgb(255,255,255);
                color: black;
                border: 1px solid #666666;
                border-radius: 2px;
                padding: 4px 8px;
            }
            QPushButton:hover {
                background-color: #dcdcdc;
            }
            QPushButton:pressed {
                background-color: #c8c8c8;
            }
        """)

        button_layout = QVBoxLayout(self.button_box)
        button_layout.setContentsMargins(8, 8, 8, 8)
        button_layout.setSpacing(6)

        self.print_button = QPushButton("Print")
        self.copy_button = QPushButton("Copy")
        self.save_button = QPushButton("Save")
        self.close_button = QPushButton("Cancel")

        self.print_button.setToolTip("Print the current fit report")
        self.copy_button.setToolTip("Copy the report text to clipboard")
        self.save_button.setToolTip("Save the fit report to a file")
        self.close_button.setToolTip("Close the fit report window")

        for btn in (self.print_button, self.copy_button, self.save_button, self.close_button):
            btn.setFixedSize(100, 32)
            btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            button_layout.addWidget(btn, alignment=Qt.AlignTop)

        button_layout.addStretch(1)

        # top_layout.addWidget(self.method_box, 0)
        # top_layout.addWidget(self.button_box, 0, alignment=Qt.AlignTop | Qt.AlignRight)

        top_layout.addWidget(self.method_box, 0, alignment=Qt.AlignLeft | Qt.AlignTop)
        top_layout.addWidget(self.button_box, 0, alignment=Qt.AlignLeft | Qt.AlignTop)
        top_layout.addStretch(1)

        # =========================
        # BOTTOM AREA (~70%)
        # =========================
        splitter = QSplitter(Qt.Horizontal)

        # LEFT: report text
        self.report_edit = QPlainTextEdit()
        self.report_edit.setReadOnly(True)
        self.report_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.report_edit.setFont(QFont("Consolas", 11))
        self.report_edit.setStyleSheet("""
            QPlainTextEdit {
                background-color: #f2f2f2;
                color: navy;
                border: 1px solid gray;
            }
        """)

        # RIGHT: plot
        self.figure = Figure(facecolor="black")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor("black")

        splitter.addWidget(self.report_edit)
        splitter.addWidget(self.canvas)
        splitter.setSizes([380, 700])

        main_layout.addWidget(top_frame, 3)
        main_layout.addWidget(splitter, 7)

        # button actions
        self.close_button.clicked.connect(self.close)
        self.copy_button.clicked.connect(self.copy_report)
        self.save_button.clicked.connect(self.save_report)

    def set_header_info(self, method_text: str, time_text: str):
        self.method_label.setText(f"{method_text}\n{time_text}")

    def set_report_text(self, text: str):
        self.report_edit.setPlainText(text)

    def copy_report(self):
        self.report_edit.selectAll()
        self.report_edit.copy()

    def plot_fit(
        self,
        x_data,
        y_data,
        dy_data=None,
        x_fit=None,
        y_fit=None,
        fit_params=None,
        model_name=None
    ):
        self.ax.clear()
        self.ax.set_facecolor("black")

        is_poly = model_name is not None and model_name.startswith("Polynomial")

        # Experimental points with y-errors only if real errors exist
        show_y_errors = False

        if dy_data is not None:
            dy_arr = np.asarray(dy_data, dtype=float)

            if dy_arr.size > 0 and np.all(np.isfinite(dy_arr)):
                # Do not show error bars if all errors are exactly 1
                # (that means errors were not really provided)
                if not np.allclose(dy_arr, 1.0):
                    # also avoid drawing if all are zero or negative
                    if np.any(dy_arr > 0.0):
                        show_y_errors = True

        if show_y_errors:
            self.ax.errorbar(
                x_data,
                y_data,
                yerr=dy_arr,
                fmt="r.",
                markersize=4,
                ecolor="cyan",
                elinewidth=0.8,
                capsize=2,
                capthick=0.8
            )
        else:
            self.ax.plot(x_data, y_data, "r.", markersize=4)

        
                # Fitted curve
        if x_fit is not None and y_fit is not None:
            self.ax.plot(
                x_fit,
                y_fit,
                color="white",
                linewidth=1.2
    )

        # Extra markers:
        # baseline -> dashed green horizontal line
        # fitted center -> dashed purple vertical line
        # fitted height -> cyan cross at (a2, a0 + a1)
        if (not is_poly) and fit_params is not None and len(fit_params) >= 3:
            a0 = float(fit_params[0])  # baseline
            a1 = float(fit_params[1])  # fitted height parameter
            a2 = float(fit_params[2])  # fitted center parameter

            # baseline
            self.ax.axhline(
                y=a0,
                color="lime",
                linestyle="--",
                linewidth=1.2,
                alpha=0.95
            )

            # fitted center
            self.ax.axvline(
                x=a2,
                color="magenta",
                linestyle="-",
                linewidth=1.2,
                alpha=0.95
            )

            # fitted height marker
            y_mark = a0 + a1
            self.ax.plot(
                a2,
                y_mark,
                marker="+",
                color="#FFD700",
                markersize=15,
                markeredgewidth=2.0,
                linestyle="None"
            )

        self.ax.tick_params(colors="white", which="both")
        for spine in self.ax.spines.values():
            spine.set_color("white")

        self.ax.set_xlabel("wavelength (nm)", color="white", loc='right')
        self.ax.set_ylabel("Intensity", color="white", loc='top')

        self.figure.tight_layout()
        self.canvas.draw()

    def save_report(self):
        file_name, _ = QFileDialog.getSaveFileName(
            self,
            "Save Report",
            "fit_report.txt",
            "Text Files (*.txt);;All Files (*)"
        )

        if file_name:
            with open(file_name, "w", encoding="utf-8") as f:
                f.write(self.report_edit.toPlainText())

    def print_report(self):
        printer = QPrinter(QPrinter.HighResolution)
        dialog = QPrintDialog(printer, self)

        if dialog.exec_() == QPrintDialog.Accepted:
            self.report_edit.print_(printer)


    def closeEvent(self, event):
        parent = self.parent()
        if parent is not None and hasattr(parent, "_fit_report_window"):
            parent._fit_report_window = None
        super().closeEvent(event)