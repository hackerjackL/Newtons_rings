from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class ImageSpec:
    height: int
    width: int
    pixel_size_m: float
    bit_depth: int = 8
    gamma: float = 1.0


def _safe_clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _make_grid(h: int, w: int, pixel_size_m: float, center_xy_px: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.indices((h, w), dtype=np.float64)
    cx, cy = center_xy_px
    dx = (xx - cx) * pixel_size_m
    dy = (yy - cy) * pixel_size_m
    r = np.sqrt(dx * dx + dy * dy)
    return xx, yy, r


def _apply_illumination(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    vignetting_strength: float,
    gx: float,
    gy: float,
    radial: float,
) -> np.ndarray:
    h, w = img.shape
    x = (xx / max(w - 1, 1)) * 2.0 - 1.0
    y = (yy / max(h - 1, 1)) * 2.0 - 1.0
    r2 = x * x + y * y

    grad = 1.0 + gx * x + gy * y + radial * r2
    grad = np.clip(grad, 0.2, 2.5)

    vign = 1.0 - vignetting_strength * r2
    vign = np.clip(vign, 0.0, 1.0)

    out = img * grad * vign
    return out


def _apply_occlusion(
    img: np.ndarray,
    rng: np.random.Generator,
    probability: float,
    num_blobs_min: int,
    num_blobs_max: int,
    radius_px_min: int,
    radius_px_max: int,
) -> np.ndarray:
    if rng.random() >= probability:
        return img
    h, w = img.shape
    n_blobs = int(rng.integers(num_blobs_min, num_blobs_max + 1))
    yy, xx = np.indices((h, w))
    mask = np.ones((h, w), dtype=np.float64)
    for _ in range(n_blobs):
        cx = float(rng.uniform(0, w - 1))
        cy = float(rng.uniform(0, h - 1))
        rr = float(rng.integers(radius_px_min, radius_px_max + 1))
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rr * rr
        # 用较暗的遮挡模拟灰尘/污点
        alpha = float(rng.uniform(0.2, 0.8))
        mask[blob] *= alpha
    return img * mask


def _apply_camera_noise(
    img01: np.ndarray,
    rng: np.random.Generator,
    photons_per_pixel: float,
    read_noise_e: float,
    dark_offset: float,
    saturation_level: float,
) -> np.ndarray:
    img01 = _safe_clip01(img01)

    # 暗电平/偏置（先加，便于模拟照明偏置）
    img01 = _safe_clip01(img01 + dark_offset)

    # 饱和（模拟full-well/ADC饱和）
    img01 = np.clip(img01, 0.0, float(saturation_level))

    # Poisson（shot noise）
    lam = img01 * photons_per_pixel
    lam = np.clip(lam, 0.0, 1e9)
    shot = rng.poisson(lam=lam).astype(np.float64) / max(photons_per_pixel, 1e-12)

    # Gaussian（read noise，按“电子数”等效为归一化噪声）
    if read_noise_e > 0:
        shot = shot + rng.normal(loc=0.0, scale=read_noise_e / max(photons_per_pixel, 1e-12), size=img01.shape)

    return _safe_clip01(shot)


def _to_uint(img01: np.ndarray, bit_depth: int, gamma: float) -> np.ndarray:
    img01 = _safe_clip01(img01)
    if gamma is not None and float(gamma) != 1.0:
        g = float(gamma)
        # gamma<1 提亮；gamma>1 压暗
        img01 = np.power(img01, 1.0 / g)
    levels = int(2**bit_depth - 1)
    return (img01 * levels + 0.5).astype(np.uint16 if bit_depth > 8 else np.uint8)


def _gaussian_spectrum_weights(wavelengths_m: np.ndarray, center_m: float, fwhm_m: float) -> np.ndarray:
    """
    高斯谱权重（未归一化 -> 归一化）。
    fwhm -> sigma: sigma = fwhm / (2*sqrt(2*ln2))
    """
    sigma = float(fwhm_m) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)
    sigma = max(sigma, 1e-12)
    w = np.exp(-0.5 * ((wavelengths_m - float(center_m)) / sigma) ** 2)
    s = float(np.sum(w))
    if s <= 0:
        return np.ones_like(wavelengths_m, dtype=np.float64) / max(len(wavelengths_m), 1)
    return (w / s).astype(np.float64)


def _spectral_grid(center_m: float, fwhm_m: float, num: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    在 center±3sigma 范围内均匀采样 num 个波长点，并返回归一化高斯权重。
    """
    num = int(max(3, num))
    sigma = float(fwhm_m) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)
    sigma = max(sigma, 1e-12)
    lo = float(center_m) - 3.0 * sigma
    hi = float(center_m) + 3.0 * sigma
    wavelengths = np.linspace(lo, hi, num=num, dtype=np.float64)
    weights = _gaussian_spectrum_weights(wavelengths, center_m=center_m, fwhm_m=fwhm_m)
    return wavelengths, weights


class NewtonRingsSimulator:
    """
    三层生成：
    - L0：理想干涉（薄膜厚度 -> 相位 -> 强度）
    - L1：成像链（照明梯度/暗角 + PSF模糊）
    - L2：相机链（泊松-高斯噪声 + 饱和/量化 + 遮挡）
    """

    def __init__(self, image: ImageSpec):
        self.image = image

    def render(
        self,
        params: Dict,
        rng: np.random.Generator,
        layer: str = "L2",
        return_maps: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h, w = int(self.image.height), int(self.image.width)

        # 关键物理参数
        light_mode = str(params.get("light_mode", "narrowband")).lower()
        wavelength_m = float(params["wavelength_m"])  # 作为“参考波长”（单色/窄带为真实λ；白光为中心λ）
        n = float(params["refractive_index"])
        R = float(params["curvature_radius_m"])
        t0 = float(params["t0_m"])
        phi0 = float(params["phase_offset_rad"])
        V = float(params["visibility"])

        # 中心（像素）
        cx = (w - 1) / 2.0 + float(params.get("center_dx_px", 0.0))
        cy = (h - 1) / 2.0 + float(params.get("center_dy_px", 0.0))

        xx, yy, r = _make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        # 薄膜厚度（近轴）：t(r)=t0 + r^2/(2R)
        # 注意：r 是米；R 是米
        t = t0 + (r * r) / (2.0 * max(R, 1e-12))

        # 强度：用 base/contrast 模拟背景反射与对比度（相机/光路增益可解释）
        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        if light_mode in ("white", "white_spectrum", "broadband"):
            center = float(params.get("white_center_wavelength_m", wavelength_m))
            fwhm = float(params.get("white_fwhm_m", 2.0e-7))
            num = int(params.get("white_num_samples", 21))
            wl, wgt = _spectral_grid(center_m=center, fwhm_m=fwhm, num=num)

            # phi(λ) = (4*pi*n/λ)*t + phi0
            # 为节省内存，这里用逐λ累加（K<=41 时很快）
            cos_acc = np.zeros((h, w), dtype=np.float64)
            for lam_i, wi in zip(wl, wgt):
                phi_i = (4.0 * np.pi * n / max(float(lam_i), 1e-12)) * t + phi0
                cos_acc += float(wi) * np.cos(phi_i)

            I_ideal = base + contrast * (0.5 + 0.5 * V * cos_acc)
            I_ideal = _safe_clip01(I_ideal)
            # maps 里存一个参考相位（center λ），便于 debug/可视化
            phi = (4.0 * np.pi * n / max(center, 1e-12)) * t + phi0
        else:
            # 单色/窄带：每张图一个 λ
            phi = (4.0 * np.pi * n / max(wavelength_m, 1e-12)) * t + phi0
            I_ideal = base + contrast * (0.5 + 0.5 * V * np.cos(phi))
            I_ideal = _safe_clip01(I_ideal)

        I = I_ideal.copy()

        if layer.upper() in ("L1", "L2"):
            I = _apply_illumination(
                I,
                xx=xx,
                yy=yy,
                vignetting_strength=float(params["vignetting_strength"]),
                gx=float(params["illumination_gx"]),
                gy=float(params["illumination_gy"]),
                radial=float(params["illumination_radial"]),
            )
            I = _safe_clip01(I)

            sigma = float(params["blur_sigma_px"])
            if sigma > 0:
                I = gaussian_filter(I, sigma=sigma, mode="reflect")

            # 模拟相机自动曝光：把均值拉到 target_mean（避免出现几乎全黑/全白）
            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                m = float(np.mean(I))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I = _safe_clip01(I * gain)

        if layer.upper() == "L2":
            I = _apply_camera_noise(
                I,
                rng=rng,
                photons_per_pixel=float(params["photons_per_pixel"]),
                read_noise_e=float(params["read_noise_e"]),
                dark_offset=float(params["dark_offset"]),
                saturation_level=float(params["saturation_level"]),
            )
            I = _apply_occlusion(
                I,
                rng=rng,
                probability=float(params.get("occlusion_probability", 0.0)),
                num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)),
                num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)),
                radius_px_min=int(params.get("occlusion_radius_px_min", 0)),
                radius_px_max=int(params.get("occlusion_radius_px_max", 0)),
            )

        img_uint = _to_uint(I, bit_depth=int(self.image.bit_depth), gamma=float(self.image.gamma))

        maps: Dict[str, np.ndarray] = {}
        if return_maps:
            maps = {
                "t_m": t.astype(np.float32),
                "phi_rad": phi.astype(np.float32),
                "ideal01": I_ideal.astype(np.float32),
            }

        return img_uint, maps


