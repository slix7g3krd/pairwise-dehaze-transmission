"""暗通道先验去雾：分块大气光、透射率下限、导向滤波、高度雾与场景自适应。

针对原始实现的六类问题：

1. 全局大气光在大片天空下被高估、近景压暗 -> :func:`atmosphere_per_tile`
   分块估计大气光，再双线性插值成逐像素大气光图，天空块不会劫持全局估计。
2. 白色墙面被暗通道误判为浓雾、纹理抹平 -> :func:`transmission_floor`
   给透射率加下限，墙面处保留最小透射，避免过度去雾。
3. 透射率图未做导向滤波、边缘方块光晕/树枝亮边 -> :func:`guided_filter_refine`
   以原图为导向的保边滤波细化透射率。
4. 雾浓度按距离线性、山谷过曝山顶仍灰 -> :func:`height_fog_model`
   按图像高度（海拔代理）建模厚度，谷底厚、山顶薄。
5. 批量固定参数、逆光片整体发蓝 -> :func:`adapt_per_scene`
   逐场景检测逆光/顺光，自适应去雾强度、透射率下限与白平衡增益。
6. 缺少结果校验 -> :func:`compare_result` / :func:`validate_dehaze` /
   :func:`metrics` / :func:`audit` 做对比指标与质量审计。

主流水线::

    load -> adapt_per_scene -> estimate -> dehaze -> export
                                  |---------- compare_result / validate_dehaze
    任意环节异常 -> fallback 保守去雾；determinism 校验可复现性。

所有图像在模块内统一为 RGB、float64、取值 [0, 1] 的 ndarray。
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 默认参数
# ---------------------------------------------------------------------------
DEFAULT_T_MIN = 0.1          # 透射率下限，防止白墙等高亮物体被过度去雾
DEFAULT_OMEGA = 0.92         # 去雾强度，保留少量雾显得自然
DEFAULT_PATCH = 15           # 暗通道局部窗口
DEFAULT_TILES = 4            # 大气光分块数（4x4）
GUIDED_RADIUS = 40           # 导向滤波窗口半径
GUIDED_EPS = 1e-3            # 导向滤波正则项，越大越平滑
TOP_RATIO = 0.001            # 每块内取暗通道最亮像素的前 0.1% 估计大气光


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _as_float_rgb(image: np.ndarray) -> np.ndarray:
    """归一化为 RGB float64、[0, 1]。"""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float64) / 255.0
    else:
        arr = arr.astype(np.float64)
        if arr.size and float(np.nanmax(arr)) > 1.5:
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _synthetic_foggy(seed: int = 0, size: int = 64) -> np.ndarray:
    """生成确定性的合成雾图：含天空、白墙与高度雾，用于自检与可复现测试。"""
    rng = np.random.default_rng(int(seed))
    h = w = int(size)
    yy, xx = np.mgrid[0:h, 0:w] / max(1, size - 1)
    horizon = 0.45
    sky = yy < horizon

    base = np.zeros((h, w, 3), np.float64)
    # 上部偏蓝亮天空，下部带纹理的地面
    base[..., 0] = np.where(sky, 0.30 + 0.15 * (1.0 - yy), 0.25 + 0.20 * xx)
    base[..., 1] = np.where(sky, 0.40 + 0.15 * (1.0 - yy), 0.22 + 0.10 * yy)
    base[..., 2] = np.where(sky, 0.55 + 0.20 * (1.0 - yy), 0.18)
    # 左侧白墙：暗通道先验的经典失效场景
    wall = (xx > 0.10) & (xx < 0.35) & (yy > 0.55) & (yy < 0.85)
    base[wall] = 0.80
    # 空间相关的平滑噪声（模拟传感器/纹理），而非独立椒盐，
    # 后者经去雾除法会被放大成不真实的彩噪
    noise = cv2.GaussianBlur(
        rng.normal(0.0, 0.02, base.shape), (0, 0),
        sigmaX=1.2, sigmaY=1.2,
    )
    base += noise

    # 高度雾：地平线以下越靠近谷底（画面下方）雾越厚
    depth = np.clip((yy - horizon) / max(1e-6, 1.0 - horizon), 0.0, 1.0) ** 1.3
    transmission = np.exp(-1.1 * depth)[..., None]
    atmosphere = np.array([0.82, 0.86, 0.90])
    foggy = base * transmission + atmosphere * (1.0 - transmission)
    # 天空本身应接近大气光（场景最亮层），仅保留轻微纹理与蓝渐变；
    # 否则大气光在物理上不可能低于天空，分块估计会失去参照
    sky_tex = cv2.GaussianBlur(
        rng.normal(0.0, 0.012, (h, w, 3)), (0, 0), 1.2
    )
    sky_tint = (1.0 - yy)[..., None] * np.array([-0.03, 0.0, 0.04])
    foggy = np.where(sky[..., None],
                     np.clip(atmosphere + sky_tex + sky_tint, 0.0, 1.0),
                     foggy)
    return np.clip(foggy, 0.0, 1.0)


def _coerce_image(value, size: int = 64) -> np.ndarray:
    """把多种输入统一成图像；整数被当作合成图种子，保证单参数入口也可运行。"""
    if isinstance(value, np.ndarray):
        return _as_float_rgb(value)
    if isinstance(value, (int, np.integer)):
        return _synthetic_foggy(seed=int(value), size=size)
    if isinstance(value, (str, Path)):
        return load(value)
    raise TypeError(f"无法识别的图像输入类型: {type(value)!r}")


def _luminance(image: np.ndarray) -> np.ndarray:
    return (
        0.299 * image[..., 0]
        + 0.587 * image[..., 1]
        + 0.114 * image[..., 2]
    )


def _box(image: np.ndarray, radius: int) -> np.ndarray:
    """均值滤波（导向滤波的线性窗口算子）。"""
    return cv2.boxFilter(
        image,
        ddepth=-1,
        ksize=(2 * radius + 1, 2 * radius + 1),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )


def dark_channel(image: np.ndarray, patch: int = DEFAULT_PATCH) -> np.ndarray:
    """暗通道：先对通道取最小，再做局部最小值滤波。"""
    img = _as_float_rgb(image)
    k = max(1, min(int(patch), min(img.shape[:2])))
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(img.min(axis=2), kernel)


# ---------------------------------------------------------------------------
# 修复点 1：分块估计大气光
# ---------------------------------------------------------------------------
def atmosphere_per_tile(
    image,
    tiles: int = DEFAULT_TILES,
    top_ratio: float = TOP_RATIO,
    patch: int = 7,
) -> np.ndarray:
    """分块估计大气光，返回形状 (tiles, tiles, 3) 的大气光数组。

    全局取最亮像素时，大片天空会把大气光顶到接近纯白，复原公式
    ``J = (I - A) / t + A`` 中近景因此被压暗发灰。分块后每块独立取
    暗通道最亮的前 ``top_ratio`` 像素均值，天空块只影响自己那一块；
    下游再用 :func:`_atmosphere_map` 双线性插值成平滑的逐像素 A。
    """
    img = _coerce_image(image)
    h, w = img.shape[:2]
    n = max(1, min(int(tiles), min(h, w)))
    dark = dark_channel(img, min(patch, min(h, w)))

    result = np.empty((n, n, 3), np.float64)
    for i in range(n):
        y0, y1 = i * h // n, (i + 1) * h // n
        for j in range(n):
            x0, x1 = j * w // n, (j + 1) * w // n
            block_dark = dark[y0:y1, x0:x1]
            k = max(1, int(math.ceil(block_dark.size * top_ratio)))
            # DCP 两步法：先挑块内暗通道最亮的 k 个候选像素
            # （天空/浓雾处暗通道值高），再在候选中取亮度最高像素，
            # 用候选均值而非单像素，抑制噪声与高光物体的干扰
            idx = np.argpartition(block_dark.ravel(), -k)[-k:]
            pixels = img[y0:y1, x0:x1].reshape(-1, 3)[idx]
            brightness = pixels @ np.array([0.299, 0.587, 0.114])
            n_bright = max(1, k // 4)
            top = np.argpartition(brightness, -n_bright)[-n_bright:]
            result[i, j] = pixels[top].mean(axis=0)
    return result


def _atmosphere_map(image: np.ndarray, a_tiles: np.ndarray) -> np.ndarray:
    """分块大气光双线性插值为逐像素大气光图，再做高斯平滑。

    插值只保证块间无硬边界，但块内估计含像素级噪声；天空区
    透射率接近 1，复原时 (I-A) 的噪声会被直接放大成彩噪，
    因此大气光图必须是平滑场，不能跟随像素噪声。
    """
    h, w = image.shape[:2]
    a_map = cv2.resize(a_tiles, (w, h), interpolation=cv2.INTER_LINEAR)
    sigma = max(3.0, min(h, w) / 40.0)
    for c in range(3):
        a_map[..., c] = cv2.GaussianBlur(a_map[..., c], (0, 0), sigma)
    return a_map


# ---------------------------------------------------------------------------
# 修复点 2：透射率下限
# ---------------------------------------------------------------------------
def transmission_floor(t, t_min: float = DEFAULT_T_MIN) -> np.ndarray:
    """限制透射率不低于 ``t_min``（同时不超过 1）。

    白墙、白色路面等高亮物体本身暗通道就大，直接按
    ``t = 1 - omega * dark`` 会得到接近 0 的透射率，被当成浓雾
    过度去雾、纹理抹平。下限保证这些区域仍保留最小透射、颜色不被压垮。
    """
    arr = np.asarray(t, dtype=np.float64)
    return np.clip(arr, float(t_min), 1.0)


# ---------------------------------------------------------------------------
# 修复点 3：导向滤波细化
# ---------------------------------------------------------------------------
def guided_filter_refine(guide, src=None, radius: int = GUIDED_RADIUS,
                         eps: float = GUIDED_EPS) -> np.ndarray:
    """以 ``guide`` 为导向图对透射率 ``src`` 做保边导向滤波（He 等，2010）。

    暗通道按局部窗口取最小值，粗透射率在窗口边界产生方块状光晕，
    树枝等细线周围出现亮边。导向滤波假设输出与导向图局部线性，
    窗口内均值化线性系数，既抹平方块又跟随原图边缘。
    只传一个参数时退化为对该图自身做导向平滑。
    """
    guide_img = _coerce_image(guide)
    if src is None:
        src_img = guide_img
    elif isinstance(src, np.ndarray):
        src_img = src.astype(np.float64)
    else:
        src_img = _coerce_image(src)

    # OpenCV 5 的 cvtColor 不接受 float64，直接用亮度加权，数值精度更高
    i_img = _luminance(guide_img)
    p_img = src_img if src_img.ndim == 2 else _luminance(src_img)
    r = max(1, min(int(radius), max(1, min(i_img.shape) // 4)))

    mean_i = _box(i_img, r)
    mean_p = _box(p_img, r)
    corr_i = _box(i_img * i_img, r)
    corr_ip = _box(i_img * p_img, r)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i
    return _box(a, r) * i_img + _box(b, r)


# ---------------------------------------------------------------------------
# 修复点 4：高度雾模型
# ---------------------------------------------------------------------------
def height_fog_model(shape, horizon: float = 0.5, beta: float = 0.6,
                     gamma: float = 1.0,
                     t_min: float = DEFAULT_T_MIN) -> np.ndarray:
    """按高度建模雾浓度，返回与画面同形的透射率图（HxW，[t_min, 1]）。

    山谷中的雾是高度雾：海拔越低（画面越靠下、地平线以下越深）
    雾越厚，海拔高的山顶雾很薄。线性距离模型会把山谷打到过曝
    而山顶仍灰。这里以归一化行坐标作为海拔代理，地平线以下
    深度 ``d = ((y - horizon) / (1 - horizon)) ** gamma``，
    透射率 ``t = exp(-beta * d)``，地平线以上保持 1（不额外加雾）。

    ``shape`` 可以是 (H, W) 元组、图像数组或单个整数（方形边长）。
    """
    if isinstance(shape, np.ndarray):
        h, w = shape.shape[:2]
    elif isinstance(shape, (tuple, list)):
        h, w = int(shape[0]), int(shape[1])
    else:
        h = w = max(1, int(shape))

    y = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    depth = np.clip(
        (y - horizon) / max(1e-6, 1.0 - float(horizon)), 0.0, 1.0
    ) ** float(gamma)
    t = np.exp(-float(beta) * depth)
    t = np.broadcast_to(t, (h, w)).copy()
    return np.clip(t, float(t_min), 1.0)


# ---------------------------------------------------------------------------
# 修复点 5：逐场景自适应
# ---------------------------------------------------------------------------
def adapt_per_scene(image, tiles: int = DEFAULT_TILES) -> dict:
    """检测场景光照并返回一组去雾参数，替代批量处理的固定参数。

    诊断量：天空占比、蓝色色偏（B-R）、下半幅亮度、对比度、
    暗通道均值（雾浓度代理）。逆光时蓝色色偏大、地面偏暗，
    判定 ``backlight`` 后降低去雾强度、抬高透射率下限并加强
    白平衡校正，避免逆光片整体发蓝；顺光/浓雾场景用更强的去雾。
    """
    img = _coerce_image(image)
    h, w = img.shape[:2]
    lum = _luminance(img)
    top = max(1, h // 3)

    sky_lum = lum[:top]
    sky_rgb = img[:top]
    sky_sat = (sky_rgb.max(axis=2) - sky_rgb.min(axis=2))
    sky_ratio = float(np.mean((sky_lum > 0.70) & (sky_sat < 0.15)))

    blue_cast = float((img[..., 2] - img[..., 0]).mean())
    lower_lum = float(lum[2 * h // 3:].mean())
    backlit_score = float(np.clip(blue_cast * 2.0 + (0.5 - lower_lum), 0.0, 1.0))
    backlit = backlit_score > 0.25

    fog_density = float(dark_channel(img).mean())
    if backlit:
        omega, t_min = 0.85, 0.15          # 逆光：弱去雾、高下限，保暗部
    elif fog_density > 0.45:               # 浓雾顺光：可以去得狠一些
        omega, t_min = 0.95, 0.08
    else:
        omega, t_min = DEFAULT_OMEGA, DEFAULT_T_MIN

    # 高度雾强度随天空占比增大：开阔山谷场景给更大权重
    beta = float(0.35 + 0.50 * sky_ratio)
    height_weight = float(np.clip(0.35 + 0.40 * sky_ratio, 0.0, 0.85))

    # 灰度世界白平衡；逆光下加强校正抵消发蓝
    means = img.reshape(-1, 3).mean(axis=0)
    strength = 1.3 if backlit else 0.8
    gain = 1.0 + strength * (means.mean() - means) / max(1e-6, means.mean())
    gain = np.clip(gain, 0.85, 1.18)

    contrast = float(lum.std())
    return {
        "lighting": "backlight" if backlit
        else ("flat" if contrast < 0.08 else "frontlight"),
        "omega": float(omega),
        "t_min": float(t_min),
        "tiles": int(tiles),
        "patch": DEFAULT_PATCH,
        "guided_radius": GUIDED_RADIUS,
        "guided_eps": GUIDED_EPS,
        "beta": beta,
        "gamma": 1.3,
        "horizon": 0.5,
        "height_weight": height_weight,
        "white_balance": gain.astype(np.float64),
        "mean_luminance": float(lum.mean()),
        "contrast": contrast,
        "sky_ratio": sky_ratio,
        "backlit_score": backlit_score,
        "fog_density": fog_density,
    }


# ---------------------------------------------------------------------------
# 估计与复原
# ---------------------------------------------------------------------------
def estimate(image, params: dict | None = None) -> dict:
    """完整估计：分块大气光 -> 暗通道粗透射 -> 导向滤波 -> 下限 -> 高度雾融合。"""
    img = _coerce_image(image)
    if params is None:
        params = adapt_per_scene(img)

    a_tiles = atmosphere_per_tile(img, tiles=params["tiles"])
    a_map = _atmosphere_map(img, a_tiles)
    a_global = np.median(a_tiles.reshape(-1, 3), axis=0)

    normalized = img / np.maximum(a_map, 1e-3)
    dark = dark_channel(normalized, params["patch"])
    t_coarse = 1.0 - params["omega"] * dark
    # 滤波前先托底：避免白墙等处近零透射率参与导向滤波的线性系数
    t_coarse = transmission_floor(t_coarse, params["t_min"])

    # 导向滤波细化，滤波后再次施加下限保证最终约束
    t_refined = guided_filter_refine(
        img, t_coarse, params["guided_radius"], params["guided_eps"]
    )
    t_refined = transmission_floor(t_refined, params["t_min"])

    # 高度雾透射率与 DCP 透射率融合（两类消光叠加，按权重相乘）
    t_height = height_fog_model(
        img.shape[:2],
        horizon=params["horizon"],
        beta=params["beta"],
        gamma=params.get("gamma", 1.0),
        t_min=params["t_min"],
    )
    w = float(params["height_weight"])
    t_final = transmission_floor(
        t_refined * (w + (1.0 - w) * t_height), params["t_min"]
    )

    return {
        "image": img,
        "dark": dark,
        "atmosphere_tiles": a_tiles,
        "atmosphere_map": a_map,
        "atmosphere": a_global,
        "t_coarse": t_coarse,
        "t_refined": t_refined,
        "t_height": t_height,
        "transmission": t_final,
        "params": params,
    }


def dehaze(image, params: dict | None = None) -> np.ndarray:
    """去雾复原：``J = (I - A) / t + A``，随后做场景白平衡。

    估计环节出现任何异常都退到 :func:`fallback`，保证批量任务不中断。
    """
    img = _coerce_image(image)
    try:
        est = estimate(img, params)
    except Exception as exc:  # pragma: no cover - 防御性分支
        return fallback(img, exc)["image"]

    t = est["transmission"][..., None]
    a = est["atmosphere_map"]
    recovered = (img - a) / t + a
    # 高透射区（天空、近景）本就接近无雾，除法只会放大传感器噪声；
    # 按透射率软混合，t 越大越信任原像素，t 越小越信任复原结果
    recovered = t * img + (1.0 - t) * recovered
    gain = est["params"]["white_balance"].reshape(1, 1, 3)
    result = np.clip(recovered * gain, 0.0, 1.0).astype(np.float64)
    # 除以小透射率会放大传感器噪声（天空区尤甚）。转 YUV 只对色度
    # 通道做温和双边滤波，亮度通道不动，压彩噪同时保留边缘纹理
    bgr = cv2.cvtColor(np.round(result * 255.0).astype(np.uint8),
                       cv2.COLOR_RGB2BGR)
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    for c in (1, 2):
        yuv[..., c] = cv2.bilateralFilter(yuv[..., c], d=7,
                                          sigmaColor=35, sigmaSpace=7)
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def batch_dehaze(sources, params: dict | None = None) -> list:
    """批量去雾：默认每张图独立 :func:`adapt_per_scene`，不再全量套固定参数。"""
    output = []
    for source in sources:
        img = load(source) if isinstance(source, (str, Path)) else _as_float_rgb(source)
        scene_params = params if params is not None else adapt_per_scene(img)
        output.append(dehaze(img, scene_params))
    return output


# ---------------------------------------------------------------------------
# 修复点 6：结果对比与校验
# ---------------------------------------------------------------------------
def _image_metrics(image: np.ndarray) -> dict:
    img = _as_float_rgb(image)
    lum = _luminance(img)
    gray = lum.astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    hsv = cv2.cvtColor((img * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)
    channel_mean = img.reshape(-1, 3).mean(axis=0)
    return {
        "luminance": float(lum.mean()),
        "contrast": float(lum.std()),
        "saturation": float(hsv[..., 1].mean() / 255.0),
        "sharpness": float(np.mean(gx ** 2 + gy ** 2)),
        "overexposed": float(np.mean(lum > 0.97)),
        "underexposed": float(np.mean(lum < 0.03)),
        "color_cast": float(np.abs(channel_mean - channel_mean.mean()).max()),
        "channel_mean": channel_mean.tolist(),
    }


def metrics(image) -> dict:
    """单幅图的客观统计量。"""
    return _image_metrics(_coerce_image(image))


def compare_result(before, after=None) -> dict:
    """对比去雾前后指标，给出对比度/饱和度/清晰度增益与过曝、色偏检查结论。"""
    img_before = _coerce_image(before)
    img_after = dehaze(img_before) if after is None else _as_float_rgb(after)

    m_before = _image_metrics(img_before)
    m_after = _image_metrics(img_after)

    def ratio(a: float, b: float) -> float:
        return float(a / max(b, 1e-6))

    contrast_gain = ratio(m_after["contrast"], m_before["contrast"])
    saturation_gain = ratio(m_after["saturation"], m_before["saturation"])
    sharpness_gain = ratio(m_after["sharpness"], m_before["sharpness"])
    overexposed_delta = m_after["overexposed"] - m_before["overexposed"]

    issues: list[str] = []
    if contrast_gain < 1.05:
        issues.append("对比度提升不足 5%")
    if sharpness_gain < 1.0:
        issues.append("清晰度下降，疑似纹理被抹平")
    if overexposed_delta > 0.02:
        issues.append("过曝像素占比增加超过 2%，疑似大气光高估")
    if m_after["color_cast"] > 0.15:
        issues.append("结果存在明显偏色")
    if not np.isfinite(img_after).all():
        issues.append("结果包含非有限值")

    return {
        "before": m_before,
        "after": m_after,
        "contrast_gain": contrast_gain,
        "saturation_gain": saturation_gain,
        "sharpness_gain": sharpness_gain,
        "overexposed_delta": overexposed_delta,
        "passed": not issues,
        "issues": issues,
    }


def validate_dehaze(before, after=None) -> dict:
    """结构与质量双重校验：形状、有限性、取值范围、非空图、对比指标。"""
    img_before = _coerce_image(before)
    img_after = dehaze(img_before) if after is None else _as_float_rgb(after)

    checks = {
        "same_shape": img_before.shape == img_after.shape,
        "finite": bool(np.isfinite(img_after).all()),
        "in_range": bool(img_after.min() >= 0.0 and img_after.max() <= 1.0),
        "not_blank": float(img_after.std()) > 1e-4,
    }
    comparison = compare_result(img_before, img_after)
    checks["quality_pass"] = comparison["passed"]
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "comparison": comparison,
    }


def audit(result) -> dict:
    """对去雾结果（图像、estimate 字典或 compare 字典）做质量审计。"""
    if isinstance(result, dict):
        if "issues" in result:
            issues = list(result["issues"])
            stats = result.get("after", {})
        elif "transmission" in result:
            stats = _image_metrics(
                dehaze(result["image"], result["params"])
            )
            issues = []
            t = result["transmission"]
            if float(t.min()) <= result["params"]["t_min"] + 1e-9 and \
                    float(np.mean(t <= result["params"]["t_min"] + 1e-9)) > 0.25:
                issues.append("超过 25% 像素触及透射率下限，参数可能过激进")
        else:
            stats, issues = {}, ["无法识别的结果字典结构"]
    else:
        stats = _image_metrics(_coerce_image(result))
        issues = []

    if stats.get("overexposed", 0.0) > 0.05:
        issues.append("过曝像素超过 5%")
    if stats.get("underexposed", 0.0) > 0.05:
        issues.append("欠曝像素超过 5%")
    if stats.get("color_cast", 0.0) > 0.15:
        issues.append("色偏超出阈值")

    severity = "critical" if any("非有限" in x for x in issues) \
        else ("warning" if issues else "info")
    return {"severity": severity, "issues": issues, "stats": stats}


def fallback(image, error=None) -> dict:
    """保守降级去雾：固定弱强度、高透射率下限、全局百分位大气光。

    主流程异常时保证仍返回有限、可用的图像，批量任务不中断。
    """
    img = _coerce_image(image)
    atmosphere = np.percentile(img.reshape(-1, 3), 95, axis=0)
    dark = dark_channel(img, DEFAULT_PATCH)
    t = transmission_floor(1.0 - 0.80 * dark, 0.15)[..., None]
    recovered = np.clip((img - atmosphere) / t + atmosphere, 0.0, 1.0)
    return {
        "image": recovered.astype(np.float64),
        "degraded": True,
        "error": None if error is None else repr(error),
        "params": {"omega": 0.80, "t_min": 0.15},
    }


def determinism(seed: int = 0) -> dict:
    """同一合成图连跑两次完整流水线，校验逐位可复现。"""
    seed_value = int(seed)
    img = _synthetic_foggy(seed=seed_value)
    params = adapt_per_scene(img)
    run_1 = dehaze(img, params)
    run_2 = dehaze(img, dict(params))
    max_diff = float(np.abs(run_1 - run_2).max())
    return {
        "seed": seed_value,
        "identical": max_diff == 0.0,
        "max_abs_diff": max_diff,
    }


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def load(source) -> np.ndarray:
    """读图为 RGB float64 [0, 1]；ndarray 直接归一化；整数生成确定性合成雾图。"""
    if isinstance(source, np.ndarray):
        return _as_float_rgb(source)
    if isinstance(source, (int, np.integer)):
        return _synthetic_foggy(seed=int(source))
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.fromfile(path, dtype=np.uint8)  # 兼容非 ASCII 路径
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法解码图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def export(image, path: str | Path | None = None):
    """写出 PNG；``path`` 为 None 时返回 PNG 字节流，便于无盘环境自检。"""
    img = _coerce_image(image)
    bgr = cv2.cvtColor(
        np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )
    if path is None:
        ok, buffer = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("PNG 编码失败")
        return buffer.tobytes()
    path = str(path)
    if not cv2.imwrite(path, bgr):
        raise OSError(f"写入失败: {path}")
    return path


__all__ = [
    "atmosphere_per_tile",
    "transmission_floor",
    "guided_filter_refine",
    "height_fog_model",
    "adapt_per_scene",
    "compare_result",
    "load",
    "estimate",
    "dehaze",
    "export",
    "validate_dehaze",
    "metrics",
    "audit",
    "fallback",
    "determinism",
    "dark_channel",
    "batch_dehaze",
]
