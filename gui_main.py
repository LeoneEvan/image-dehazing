# -*- coding: utf-8 -*-
"""
图像去雾 - 界面层 (View) + 逻辑层 (Controller)
课程设计 题目十：图像去雾

架构 (MVC)：
    Model      : dehaze_core.py（算法 + 指标，已完成）
    View       : 本文件中的 QWidget 布局 + 直方图弹窗
    Controller : 本文件中各槽函数（响应点击、调度算法、格式转换）

本版功能：
    - 导入 / 保存图片
    - 算法下拉：原图 / 全局直方图均衡化 / CLAHE / 暗通道先验(DCP)
    - 双画布对比：左=原始雾图，右=处理结果
    - DCP 参数实时调节（ω / gamma / 天空保护）
    - 后台 QThread 执行算法，防止界面假死
    - 客观评价面板：载入清晰原图(GT) 后计算 PSNR / SSIM
                    （同时给出 雾图vsGT 基线，直观看到提升）
    - 直方图对比弹窗：原图 vs 处理结果 灰度分布（看均衡化断层/去雾平滑）

运行：python gui_main.py
依赖：PyQt5, opencv-(contrib-)python, numpy, scikit-image, matplotlib
"""

import sys
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QComboBox,
    QHBoxLayout, QVBoxLayout, QGridLayout, QFileDialog, QFrame, QSlider,
    QGroupBox, QSizePolicy, QMessageBox, QDialog,
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib

# 让 matplotlib 正常显示中文（按可用性自动选择，Windows 上用雅黑/黑体）
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "sans-serif"
]
matplotlib.rcParams["axes.unicode_minus"] = False

# Model（算法层）
from dehaze_core import hist_equalize, clahe, dehaze_dcp, compute_metrics, gray_histogram


# ============================================================
# 工具函数：OpenCV(BGR) <-> Qt 图像
# ============================================================

def bgr_to_qpixmap(bgr):
    """
    把 OpenCV 的 BGR numpy 数组转成 QPixmap。
    要点：BGR->RGB、内存连续、Format_RGB888、用 copy() 让 Qt 自己持有数据，
    否则会出现错色或图像撕裂/倾斜。
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ============================================================
# 直方图对比弹窗
# ============================================================

class HistogramDialog(QDialog):
    """显示 原图 vs 处理结果 的灰度直方图，用于对比分析。"""

    def __init__(self, src_bgr, result_bgr, result_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle("直方图对比 — 原图 vs " + result_name)
        self.resize(720, 560)

        fig = Figure(figsize=(7, 5.4), dpi=100)
        canvas = FigureCanvas(fig)

        h_src = gray_histogram(src_bgr)
        h_res = gray_histogram(result_bgr)
        x = np.arange(256)

        # 上：原图直方图；下：处理结果直方图。共用 x 轴便于对比分布范围与断层
        ax1 = fig.add_subplot(211)
        ax1.bar(x, h_src, width=1.0, color="#7f8c9a")
        ax1.set_title("原始雾图")
        ax1.set_ylabel("像素数")
        ax1.set_xlim(0, 255)

        ax2 = fig.add_subplot(212, sharex=ax1)
        ax2.bar(x, h_res, width=1.0, color="#3b7dd8")
        ax2.set_title(result_name)
        ax2.set_xlabel("灰度级")
        ax2.set_ylabel("像素数")
        ax2.set_xlim(0, 255)

        fig.tight_layout()

        lay = QVBoxLayout(self)
        lay.addWidget(canvas)


# ============================================================
# 后台工作线程（QThread 骨架）
# ============================================================

class DehazeWorker(QThread):
    """
    在后台线程执行算法，完成后通过信号把结果送回主线程。
    即使二期接入推理很慢的 FFA-Net，界面也不会假死。
    """
    finished_sig = pyqtSignal(object, float)  # (结果BGR, 耗时ms)
    error_sig = pyqtSignal(str)

    def __init__(self, img_bgr, algo, params):
        super().__init__()
        self.img = img_bgr
        self.algo = algo
        self.params = params

    def run(self):
        try:
            t0 = time.time()
            if self.algo == "original":
                out = self.img.copy()
            elif self.algo == "he":
                out = hist_equalize(self.img)
            elif self.algo == "clahe":
                out = clahe(self.img)
            elif self.algo == "dcp":
                out = dehaze_dcp(self.img, **self.params)
            else:
                out = self.img.copy()
            elapsed = (time.time() - t0) * 1000.0
            self.finished_sig.emit(out, elapsed)
        except Exception as e:
            self.error_sig.emit(repr(e))


# ============================================================
# 主窗口
# ============================================================

class MainWindow(QMainWindow):
    ALGOS = [
        ("原图", "original"),
        ("全局直方图均衡化", "he"),
        ("CLAHE", "clahe"),
        ("暗通道先验 (DCP)", "dcp"),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("图像去雾系统 — 课程设计 题目十")
        self.resize(1180, 760)

        self.src_bgr = None
        self.result_bgr = None
        self.gt_bgr = None          # 标准清晰图 (Ground Truth)
        self.src_pixmap = None
        self.result_pixmap = None
        self.worker = None

        self._build_ui()
        self._apply_style()

    # ---------- 构建界面 ----------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # ===== 左侧控制栏 =====
        panel = QVBoxLayout()
        panel.setSpacing(8)

        title = QLabel("控制台")
        title.setObjectName("PanelTitle")
        panel.addWidget(title)

        self.btn_open = QPushButton("📂 导入图片")
        self.btn_open.clicked.connect(self.on_open)
        panel.addWidget(self.btn_open)

        self.btn_save = QPushButton("💾 保存结果")
        self.btn_save.clicked.connect(self.on_save)
        self.btn_save.setEnabled(False)
        panel.addWidget(self.btn_save)

        panel.addWidget(self._hline())

        panel.addWidget(QLabel("算法选择"))
        self.combo = QComboBox()
        for name, _ in self.ALGOS:
            self.combo.addItem(name)
        self.combo.currentIndexChanged.connect(self.on_algo_changed)
        panel.addWidget(self.combo)

        # DCP 参数组
        self.param_box = QGroupBox("DCP 参数")
        pg = QGridLayout(self.param_box)
        pg.setVerticalSpacing(6)
        self.s_omega, self.l_omega = self._make_slider(70, 100, 95)
        pg.addWidget(QLabel("ω 去雾强度"), 0, 0); pg.addWidget(self.s_omega, 0, 1); pg.addWidget(self.l_omega, 0, 2)
        self.s_gamma, self.l_gamma = self._make_slider(80, 200, 120)
        pg.addWidget(QLabel("gamma 提亮"), 1, 0); pg.addWidget(self.s_gamma, 1, 1); pg.addWidget(self.l_gamma, 1, 2)
        self.s_sky, self.l_sky = self._make_slider(0, 100, 40)
        pg.addWidget(QLabel("天空保护"), 2, 0); pg.addWidget(self.s_sky, 2, 1); pg.addWidget(self.l_sky, 2, 2)
        for s in (self.s_omega, self.s_gamma, self.s_sky):
            s.valueChanged.connect(self._on_slider_moved)
            s.sliderReleased.connect(self.process_current)
        panel.addWidget(self.param_box)

        self.btn_run = QPushButton("▶ 重新处理")
        self.btn_run.clicked.connect(self.process_current)
        self.btn_run.setEnabled(False)
        panel.addWidget(self.btn_run)

        self.btn_hist = QPushButton("📊 直方图对比")
        self.btn_hist.clicked.connect(self.on_show_histogram)
        self.btn_hist.setEnabled(False)
        panel.addWidget(self.btn_hist)

        panel.addWidget(self._hline())

        # ===== 客观评价面板 =====
        self.metric_box = QGroupBox("客观评价 (PSNR / SSIM)")
        mg = QVBoxLayout(self.metric_box)
        mg.setSpacing(4)
        self.btn_gt = QPushButton("🎯 导入清晰原图 (GT)")
        self.btn_gt.clicked.connect(self.on_load_gt)
        mg.addWidget(self.btn_gt)
        self.lbl_gt = QLabel("GT：未载入")
        self.lbl_gt.setObjectName("Hint")
        mg.addWidget(self.lbl_gt)
        self.lbl_metric_base = QLabel("雾图 vs GT：—")
        self.lbl_metric_res = QLabel("结果 vs GT：—")
        self.lbl_metric_base.setWordWrap(True)
        self.lbl_metric_res.setWordWrap(True)
        self.lbl_metric_res.setObjectName("MetricStrong")
        mg.addWidget(self.lbl_metric_base)
        mg.addWidget(self.lbl_metric_res)
        panel.addWidget(self.metric_box)

        panel.addStretch(1)
        hint = QLabel("提示：PSNR/SSIM 需载入与雾图配对的清晰原图(GT)。\n"
                      "真实雾照无 GT，可用合成雾数据或自合成图。")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        panel.addWidget(hint)

        panel_w = QWidget()
        panel_w.setLayout(panel)
        panel_w.setFixedWidth(258)
        root.addWidget(panel_w)

        # ===== 中央双画布 =====
        canvas = QVBoxLayout()
        canvas.setSpacing(6)
        labels_row = QHBoxLayout()
        cap_l = QLabel("原始雾图"); cap_r = QLabel("处理结果")
        for c in (cap_l, cap_r):
            c.setAlignment(Qt.AlignCenter); c.setObjectName("Caption")
        labels_row.addWidget(cap_l); labels_row.addWidget(cap_r)
        canvas.addLayout(labels_row)
        view_row = QHBoxLayout(); view_row.setSpacing(8)
        self.view_src = self._make_canvas("← 点击「导入图片」开始")
        self.view_res = self._make_canvas("处理结果将显示在这里")
        view_row.addWidget(self.view_src); view_row.addWidget(self.view_res)
        canvas.addLayout(view_row, 1)
        root.addLayout(canvas, 1)

        # ===== 底部信息栏 =====
        self.statusBar().setSizeGripEnabled(False)
        self.lbl_info = QLabel("就绪")
        self.statusBar().addWidget(self.lbl_info)

        self.param_box.setEnabled(False)

    def _make_canvas(self, placeholder):
        lab = QLabel(placeholder)
        lab.setAlignment(Qt.AlignCenter)
        lab.setObjectName("Canvas")
        lab.setMinimumSize(360, 360)
        lab.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        return lab

    def _make_slider(self, lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi); s.setValue(val); s.setFixedWidth(110)
        lab = QLabel(f"{val/100:.2f}"); lab.setFixedWidth(36)
        return s, lab

    def _hline(self):
        line = QFrame(); line.setFrameShape(QFrame.HLine); line.setObjectName("HLine")
        return line

    # ---------- 控制器：槽函数 ----------
    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择雾天图片", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        img = self._imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", "无法读取该图片文件。")
            return
        self.src_bgr = img
        self.src_pixmap = bgr_to_qpixmap(img)
        self._render(self.view_src, self.src_pixmap)
        self.btn_save.setEnabled(False)
        self.btn_run.setEnabled(True)
        h, w = img.shape[:2]
        self.lbl_info.setText(f"已载入：{w}×{h}")
        self._refresh_metrics()  # 新雾图，先刷新基线显示
        self.process_current()

    def on_load_gt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标准清晰图 (Ground Truth)", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        img = self._imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", "无法读取该图片文件。")
            return
        self.gt_bgr = img
        h, w = img.shape[:2]
        self.lbl_gt.setText(f"GT：已载入 {w}×{h}")
        self._refresh_metrics()

    def on_algo_changed(self, idx):
        is_dcp = (self.ALGOS[idx][1] == "dcp")
        self.param_box.setEnabled(is_dcp)
        if self.src_bgr is not None:
            self.process_current()

    def _on_slider_moved(self):
        self.l_omega.setText(f"{self.s_omega.value()/100:.2f}")
        self.l_gamma.setText(f"{self.s_gamma.value()/100:.2f}")
        self.l_sky.setText(f"{self.s_sky.value()/100:.2f}")

    def _current_algo(self):
        return self.ALGOS[self.combo.currentIndex()][1]

    def _dcp_params(self):
        h, w = self.src_bgr.shape[:2]
        return dict(
            omega=self.s_omega.value() / 100.0,
            gamma=self.s_gamma.value() / 100.0,
            sky_protect=self.s_sky.value() / 100.0,
            gr_radius=max(40, min(h, w) // 8),
        )

    def process_current(self):
        if self.src_bgr is None:
            return
        if self.worker is not None and self.worker.isRunning():
            return
        algo = self._current_algo()
        params = self._dcp_params() if algo == "dcp" else {}
        self._set_busy(True)
        self.worker = DehazeWorker(self.src_bgr, algo, params)
        self.worker.finished_sig.connect(self.on_result)
        self.worker.error_sig.connect(self.on_error)
        self.worker.start()

    def on_result(self, result_bgr, elapsed_ms):
        self.result_bgr = result_bgr
        self.result_pixmap = bgr_to_qpixmap(result_bgr)
        self._render(self.view_res, self.result_pixmap)
        self.btn_save.setEnabled(True)
        self.btn_hist.setEnabled(True)
        self._set_busy(False)
        name = self.combo.currentText()
        self.lbl_info.setText(f"算法：{name}    耗时：{elapsed_ms:.1f} ms")
        self._refresh_metrics()

    def on_error(self, msg):
        self._set_busy(False)
        QMessageBox.critical(self, "处理出错", msg)

    def on_save(self):
        if self.result_bgr is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果", "result.png", "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        ext = "." + path.split(".")[-1]
        ok, buf = cv2.imencode(ext, self.result_bgr)
        if ok:
            buf.tofile(path)
            self.lbl_info.setText(f"已保存：{path}")
        else:
            QMessageBox.warning(self, "保存失败", "无法编码该格式。")

    def on_show_histogram(self):
        if self.src_bgr is None or self.result_bgr is None:
            return
        dlg = HistogramDialog(self.src_bgr, self.result_bgr,
                              self.combo.currentText(), self)
        dlg.exec_()

    # ---------- 指标计算 ----------
    def _refresh_metrics(self):
        """有 GT 时计算 雾图vsGT(基线) 与 结果vsGT，否则显示占位。"""
        if self.gt_bgr is None:
            self.lbl_metric_base.setText("雾图 vs GT：—")
            self.lbl_metric_res.setText("结果 vs GT：（请先载入 GT）")
            return
        try:
            if self.src_bgr is not None:
                p0, s0 = compute_metrics(self.src_bgr, self.gt_bgr)
                self.lbl_metric_base.setText(f"雾图 vs GT\n   PSNR {p0:.2f}   SSIM {s0:.3f}")
            if self.result_bgr is not None:
                p1, s1 = compute_metrics(self.result_bgr, self.gt_bgr)
                self.lbl_metric_res.setText(f"结果 vs GT\n   PSNR {p1:.2f}   SSIM {s1:.3f}")
        except Exception as e:
            self.lbl_metric_res.setText("指标计算失败：" + repr(e))

    # ---------- 显示辅助 ----------
    def _render(self, label, pixmap):
        if pixmap is None:
            return
        label.setPixmap(pixmap.scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self._render(self.view_src, self.src_pixmap)
        self._render(self.view_res, self.result_pixmap)
        super().resizeEvent(event)

    def _set_busy(self, busy):
        self.btn_run.setEnabled(not busy and self.src_bgr is not None)
        self.combo.setEnabled(not busy)
        if busy:
            self.lbl_info.setText("处理中…")

    @staticmethod
    def _imread_unicode(path):
        """兼容中文路径的图片读取。"""
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    # ---------- 样式 ----------
    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f4f6f8; font-family: 'Microsoft YaHei', sans-serif; font-size: 13px; }
            #PanelTitle { font-size: 16px; font-weight: bold; color: #2c3e50; padding: 2px 0 6px 0; }
            QPushButton { background: #3b7dd8; color: white; border: none; border-radius: 6px; padding: 8px; font-size: 13px; }
            QPushButton:hover { background: #2f6cc0; }
            QPushButton:disabled { background: #b9c4cf; }
            QComboBox { padding: 6px; border: 1px solid #cfd8e3; border-radius: 6px; background: white; }
            QGroupBox { border: 1px solid #cfd8e3; border-radius: 6px; margin-top: 8px; padding: 8px 4px 4px 4px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #2c3e50; }
            #Canvas { background: #20262e; color: #8a98a8; border-radius: 8px; }
            #Caption { font-weight: bold; color: #34495e; padding: 2px; }
            #Hint { color: #7f8c9a; font-size: 12px; font-weight: normal; }
            #MetricStrong { color: #1e6f3a; font-weight: bold; }
            #HLine { color: #dfe6ee; }
            QLabel { color: #34495e; font-weight: normal; }
        """)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
