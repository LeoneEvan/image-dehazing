# 雾天图像复原系统

基于**大气散射物理模型**与**暗通道先验 (DCP)** 的单幅图像去雾软件，配备 PyQt5 交互界面，支持多算法对比、参数实时调节与 PSNR/SSIM 客观评价。

> 哈尔滨工业大学（威海）课程设计 

---

## 功能特性

- **多种去雾/增强算法**：全局直方图均衡化、CLAHE、暗通道先验 (DCP)
- **物理模型去雾**：完整实现 DCP 五步流程（暗通道 → 大气光 → 透射率 → 导向滤波细化 → 场景反解）
- **两项工程改进**：天空区透射率保护（抑制天空伪影）+ gamma 校正（补偿偏暗）
- **交互界面**：双视图对比、参数实时调节、一键保存
- **防假死设计**：算法运行于 QThread 后台线程，界面不卡顿
- **分析工具**：直方图对比弹窗、PSNR/SSIM 客观评价

##  环境与安装

```bash
# 克隆仓库
git clone https://github.com/<your-username>/image-dehazing.git
cd image-dehazing

# 安装依赖（建议先创建虚拟环境）
pip install -r requirements.txt
```

依赖：Python 3.8+、PyQt5、opencv-contrib-python、numpy、scikit-image、matplotlib

## 使用方法

```bash
# 启动图形界面
python gui_main.py

# 或：单独运行算法层自测（生成合成雾图并跑通各算法）
python dehaze_core.py
```

界面操作：导入图片 → 下拉选择算法 → 右侧查看结果。选择 DCP 时可拖动滑块实时调节参数；点击「直方图对比」查看灰度分布；点击「导入清晰原图 (GT)」后显示 PSNR/SSIM 指标。

---

## 算法原理

去雾基于大气散射模型：

```
I(x) = J(x)·t(x) + A·(1 - t(x))
```

其中 `I` 为观测雾图，`J` 为待复原清晰图，`A` 为大气光，`t(x)=e^(-βd)` 为透射率。暗通道先验（He et al., CVPR 2009）利用"无雾图像局部块中总存在低值通道"这一统计规律估计透射率，进而反解出清晰图。导向滤波用于细化透射率、消除景深边缘光晕。

## 可调参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `omega` (ω) | 0.95 | 去雾强度（保留少量雾以保持自然） |
| `t0` | 0.1 | 透射率下限（防止噪声放大） |
| `gamma` | 1.2 | 提亮系数（补偿 DCP 偏暗） |
| `sky_protect` | 0.4 | 天空保护强度（抑制天空伪影） |

将 `sky_protect=0, gamma=1.0` 即可退回原始 DCP，便于对比改进效果。

---

##  项目结构

```
image-dehazing/
├── dehaze_core.py        # 算法层（Model）：直方图/CLAHE/DCP/指标/合成雾
├── gui_main.py           # 界面层（View+Controller）：PyQt5 界面 + 线程
├── requirements.txt      # 依赖清单
├── docs/
│   └── 图像去雾_从0搭建教程.md   # 从零搭建技术教程
└── assets/               # 截图与效果图
```

采用 **MVC 架构**：算法层与界面层完全解耦（算法层不依赖任何界面库），便于独立测试与后续扩展。

##  参考

- K. He, J. Sun, X. Tang. *Single Image Haze Removal Using Dark Channel Prior*. CVPR 2009.
- K. He, J. Sun, X. Tang. *Guided Image Filtering*. ECCV 2010.
