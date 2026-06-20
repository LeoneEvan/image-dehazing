# -*- coding: utf-8 -*-
"""
图像去雾 - 核心算法层 (Model)
课程设计 题目十：图像去雾

本文件只包含纯算法函数，不涉及任何界面代码。
所有函数的输入/输出统一约定为 OpenCV 的 BGR 格式 numpy 数组 (uint8, 0-255)，
方便后续直接挂接到 PyQt 界面。

包含三个对外算法：
    1. hist_equalize(img)  —— 全局直方图均衡化
    2. clahe(img)          —— 限制对比度自适应直方图均衡化 (CLAHE)
    3. dehaze_dcp(img)     —— 暗通道先验去雾 (Dark Channel Prior)

物理模型 (对应指导书公式 E = Re^(-βd) + E(1-e^(-βd)))：
    I(x) = J(x)·t(x) + A·(1 - t(x))
    I: 观测到的雾图   J: 待复原的清晰图   A: 大气光   t(x)=e^(-βd): 透射率
"""

import cv2
import numpy as np


# ============================================================
# 一、直方图类方法（任务书要求 1）
# ============================================================

def hist_equalize(img):
    """
    全局直方图均衡化。
    对彩色图，在 YCrCb 空间只均衡亮度通道 Y，避免直接对 BGR 三通道
    各自均衡化导致的色彩偏移。
    """
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    限制对比度自适应直方图均衡化 (CLAHE)。
    在 LAB 空间只处理亮度通道 L。相比全局均衡化能抑制噪声放大、避免过曝。
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = c.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ============================================================
# 二、暗通道先验去雾 DCP（任务书要求 2，对应物理散射模型）
# ============================================================

def dark_channel(img, patch_size=15):
    """
    第 1 步：求暗通道。
    对每个像素，取其邻域内 RGB 三通道的最小值。
    实现：先对三通道取 min，再做一次最小值滤波（腐蚀）。
    img: float32, [0,1], BGR
    """
    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(min_channel, kernel)


def estimate_atmospheric_light(img, dark, top_percent=0.001):
    """
    第 2 步：估计大气光 A。
    在暗通道里取最亮的前 0.1% 像素（通常是天空/最浓雾区），
    再在原图对应位置中取亮度最高的像素值作为 A。
    返回形状 (3,) 的向量（对应 BGR）。
    """
    h, w = dark.shape
    n_pixels = h * w
    n_search = max(int(n_pixels * top_percent), 1)

    dark_vec = dark.reshape(n_pixels)
    img_vec = img.reshape(n_pixels, 3)

    # 暗通道值最大的前 n_search 个像素
    indices = np.argpartition(dark_vec, -n_search)[-n_search:]
    candidates = img_vec[indices]

    # 这些候选里，取原图整体亮度（三通道之和）最高的那个
    A = candidates[np.argmax(candidates.sum(axis=1))]
    return A.astype(np.float32)


def estimate_transmission(img, A, omega=0.95, patch_size=15):
    """
    第 3 步：估计透射率 t。
    t(x) = 1 - ω · darkchannel(I/A)
    ω≈0.95：故意保留一点点雾，避免去得太干净显得不真实。
    """
    norm = img / A  # 按通道广播
    return 1.0 - omega * dark_channel(norm, patch_size)


def guided_filter(guide, src, radius=60, eps=1e-3):
    """
    导向滤波（He 等人）。手写实现，不依赖 cv2.ximgproc，保证可移植。
    guide / src: float32 单通道，范围 [0,1]
    用于第 4 步细化透射率，把粗糙的块状 t 对齐到真实物体边缘，消除光晕。
    """
    win = (radius, radius)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, win)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, win)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, win)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, win)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, win)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, win)
    return mean_a * guide + mean_b


def refine_transmission(img_uint8, t, radius=60, eps=1e-3):
    """
    第 4 步：用导向滤波细化透射率。
    以原图灰度为引导图。优先用 ximgproc（更快），不可用则回退到手写实现。
    """
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t = t.astype(np.float32)
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.guidedFilter(gray, t, radius, eps)
    return guided_filter(gray, t, radius, eps)


def recover(img, t, A, t0=0.1):
    """
    第 5 步：反解清晰图 J。
    J(x) = (I(x) - A) / max(t(x), t0) + A
    t0=0.1 给透射率设下限，防止浓雾/天空区 t 太小放大噪声。
    """
    t = np.maximum(t, t0)
    J = (img - A) / t[:, :, np.newaxis] + A
    return np.clip(J, 0, 1)


def apply_sky_protection(img_f, t, A, strength):
    """
    天空区透射率保护（针对 DCP 的经典缺陷做的改进）。
    DCP 在大面积明亮天空区会低估透射率，导致 (I-A)/t 过度放大噪声和偏色。
    思路：像素越接近大气光 A（|I-A| 越小，多半属于天空/浓雾），就把它的
    透射率往上抬，从而减弱该区域的去雾强度，抑制粉色斑块与噪声。
    strength=0 时关闭（即原始 DCP）。
    """
    if strength <= 0:
        return t
    diff = np.max(np.abs(img_f - A.reshape(1, 1, 3)), axis=2)  # 0~1，天空处小
    sky_floor = strength * (1.0 - diff)
    return np.maximum(t, sky_floor)


def dehaze_dcp(img, patch_size=15, omega=0.95, t0=0.1,
               gr_radius=60, gr_eps=1e-3,
               gamma=1.2, sky_protect=0.4,
               return_intermediate=False):
    """
    DCP 去雾主流程（编排上面五步）。
    输入/输出：uint8 BGR 0-255。

    在标准 DCP 基础上加了两项工程改进（针对真实雾图调试得出）：
      - sky_protect: 天空区透射率保护，抑制明亮天空的伪影/噪声（0 关闭=原始DCP）
      - gamma:       去雾后 gamma 提亮，补偿 DCP 减去大气光导致的整体偏暗（1.0 关闭）

    想复现"原始 DCP 的缺陷"用于报告对比，传 sky_protect=0, gamma=1.0 即可。
    return_intermediate=True 时额外返回中间量，方便界面/报告做可视化分析。
    """
    img_f = img.astype(np.float32) / 255.0

    dark = dark_channel(img_f, patch_size)                          # 1
    A = estimate_atmospheric_light(img_f, dark)                     # 2
    t_coarse = estimate_transmission(img_f, A, omega, patch_size)   # 3
    t_refined = refine_transmission(img, t_coarse, gr_radius, gr_eps)  # 4
    t_final = apply_sky_protection(img_f, t_refined, A, sky_protect)   # 4.5 改进
    J = recover(img_f, t_final, A, t0)                             # 5

    if gamma != 1.0:                                               # 改进：提亮
        J = np.power(J, 1.0 / gamma)

    result = (np.clip(J, 0, 1) * 255).astype(np.uint8)

    if return_intermediate:
        info = {
            "dark_channel": (dark * 255).astype(np.uint8),
            "atmospheric_light": A,
            "transmission_coarse": (np.clip(t_coarse, 0, 1) * 255).astype(np.uint8),
            "transmission_refined": (np.clip(t_final, 0, 1) * 255).astype(np.uint8),
        }
        return result, info
    return result


# ============================================================
# 三、合成雾工具（用于后续 PSNR/SSIM 指标演示，制造成对 GT 数据）
# ============================================================

def synthesize_haze(clear_img, beta=1.2, A_value=0.85):
    """
    用大气散射模型给一张清晰图正向加雾，得到 (雾图, 清晰图) 配对。
    用一个简单的径向景深 d 模拟：图像中心远、边缘近。
    这样我们天然拥有 Ground Truth，可计算 PSNR/SSIM。
    返回：合成雾图 (uint8 BGR)。
    """
    h, w = clear_img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    d = d / d.max()                       # 归一化景深 0~1
    t = np.exp(-beta * d)                 # 透射率
    t = t[:, :, np.newaxis]

    J = clear_img.astype(np.float32) / 255.0
    A = A_value
    I = J * t + A * (1 - t)               # I = J·t + A·(1-t)
    return (np.clip(I, 0, 1) * 255).astype(np.uint8)


# ============================================================
# 四、客观评价指标 PSNR / SSIM
# ============================================================

def compute_metrics(result_bgr, gt_bgr):
    """
    计算复原结果相对标准清晰图(GT)的 PSNR 与 SSIM。
    PSNR 越高越好（dB）；SSIM 越接近 1 越好（结构相似度）。
    若尺寸不一致，自动把 GT 缩放到与结果相同尺寸。
    返回 (psnr, ssim)。
    """
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn

    if result_bgr.shape[:2] != gt_bgr.shape[:2]:
        gt_bgr = cv2.resize(gt_bgr, (result_bgr.shape[1], result_bgr.shape[0]))

    r = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
    # skimage 0.19+ 用 channel_axis 指定彩色通道维度
    return psnr_fn(g, r), ssim_fn(g, r, channel_axis=2)


def gray_histogram(img_bgr, bins=256):
    """返回灰度直方图（长度 bins 的计数数组），供界面直方图对比使用。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).flatten()
    return hist


# ============================================================
# 自测：生成一张合成雾图，跑通三个算法并保存对比
# ============================================================

if __name__ == "__main__":
    import os

    # 没有真实雾图时，用一张合成图自测整条流水线
    base = np.zeros((300, 400, 3), dtype=np.uint8)
    base[:, :] = (60, 120, 90)
    cv2.rectangle(base, (30, 30), (130, 130), (200, 80, 40), -1)
    cv2.rectangle(base, (260, 40), (370, 160), (40, 60, 220), -1)
    cv2.circle(base, (200, 220), 50, (230, 220, 210), -1)
    for x in range(400):
        base[260:300, x] = (int(x * 0.6), int(x * 0.4), int(x * 0.3))

    hazy = synthesize_haze(base, beta=1.4, A_value=0.85)

    out_he = hist_equalize(hazy)
    out_clahe = clahe(hazy)
    out_dcp, info = dehaze_dcp(hazy, return_intermediate=True)

    os.makedirs("selftest_out", exist_ok=True)
    cv2.imwrite("selftest_out/0_clear_gt.png", base)
    cv2.imwrite("selftest_out/1_hazy.png", hazy)
    cv2.imwrite("selftest_out/2_hist_eq.png", out_he)
    cv2.imwrite("selftest_out/3_clahe.png", out_clahe)
    cv2.imwrite("selftest_out/4_dcp.png", out_dcp)
    cv2.imwrite("selftest_out/dbg_dark.png", info["dark_channel"])
    cv2.imwrite("selftest_out/dbg_trans_coarse.png", info["transmission_coarse"])
    cv2.imwrite("selftest_out/dbg_trans_refined.png", info["transmission_refined"])

    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim

    gt_rgb = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
    hazy_rgb = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB)
    dcp_rgb = cv2.cvtColor(out_dcp, cv2.COLOR_BGR2RGB)

    print("大气光 A (BGR):", info["atmospheric_light"])
    print(f"雾图  vs GT :  PSNR={psnr(gt_rgb, hazy_rgb):.2f}  "
          f"SSIM={ssim(gt_rgb, hazy_rgb, channel_axis=2):.4f}")
    print(f"DCP   vs GT :  PSNR={psnr(gt_rgb, dcp_rgb):.2f}  "
          f"SSIM={ssim(gt_rgb, dcp_rgb, channel_axis=2):.4f}")
    print("自测完成，结果已保存到 selftest_out/")
