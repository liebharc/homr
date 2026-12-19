"""
3-stage smartphone-photo augmentation for full rendered sheet music pages:
1. Printed paper & ink appearance (flat page)
2. Realistic background + page placement + geometric warp with exact inverse map (cv2.remap)
3. Phone lighting, cast shadows, optics, sensor noise, and JPEG compression
"""

from dataclasses import dataclass

import cv2
import numpy as np

from homr.type_definitions import NDArray


@dataclass(frozen=True)
class InverseWarp:
    """Analytic inverse warp from augmented photo coordinates back to flat page coordinates."""

    h_inv: NDArray
    src_w: int
    src_h: int
    out_w: int
    out_h: int
    bend_kind: int = -1  # -1=none, 0=curl, 1=arch, 2=wave
    bend_amp: float = 0.0
    bend_flip: bool = False
    bend_freq: float = 0.0
    bend_phase: float = 0.0
    bend_y_slope: float = 0.0

    def map_grid(self, gx: NDArray, gy: NDArray) -> tuple[NDArray, NDArray]:
        if self.bend_kind >= 0:
            nx = gx / np.float32(self.out_w)
            ny = gy / np.float32(self.out_h)
            if self.bend_kind == 0:
                edge = (np.float32(1.0) - nx) if self.bend_flip else nx
                bend = np.float32(self.bend_amp) * (edge**3)
            elif self.bend_kind == 1:
                centered = (nx - np.float32(0.5)) * np.float32(2.0)
                bend = np.float32(self.bend_amp) * (centered**2 - np.float32(0.5))
            else:
                bend = np.float32(self.bend_amp) * np.sin(
                    np.float32(2.0 * np.pi * self.bend_freq) * nx + np.float32(self.bend_phase)
                )
            y_mod = np.float32(1.0) + np.float32(self.bend_y_slope) * (ny - np.float32(0.5))
            gy = gy + bend * y_mod

        h = self.h_inv
        denom = h[2, 0] * gx + h[2, 1] * gy + h[2, 2]
        map_x = ((h[0, 0] * gx + h[0, 1] * gy + h[0, 2]) / denom).astype(np.float32)
        map_y = ((h[1, 0] * gx + h[1, 1] * gy + h[1, 2]) / denom).astype(np.float32)
        return map_x, map_y

    def map_point(self, x: float, y: float) -> tuple[float, float] | None:
        if not (0.0 <= x < self.out_w and 0.0 <= y < self.out_h):
            return None
        mx, my = self.map_grid(np.array([x], dtype=np.float32), np.array([y], dtype=np.float32))
        fx, fy = float(mx[0]), float(my[0])
        if 0.0 <= fx < self.src_w and 0.0 <= fy < self.src_h:
            return fx, fy
        return None


# ---------------------------------------------------------------------------
# Stage 1: Paper & ink appearance on the flat page
# ---------------------------------------------------------------------------


def _apply_paper_and_ink(flat_bgr: NDArray, rng: np.random.Generator) -> NDArray:
    """Turns a digital black-on-white render into printed ink on off-white/warm paper."""
    h, w = flat_bgr.shape[:2]
    gray: NDArray = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Print-weight variation: heavier/bled ink (erode bright) or thinner/faint print (dilate bright)
    if rng.random() < 0.45:
        kernel = np.ones((2, 2), dtype=np.uint8)
        if rng.random() < 0.5:
            morphed = cv2.erode(gray, kernel)
            alpha = float(rng.uniform(0.25, 0.65))
        else:
            morphed = cv2.dilate(gray, kernel)
            alpha = float(rng.uniform(0.20, 0.45))
        gray = alpha * morphed + (1.0 - alpha) * gray

    # Slight print softening so vector edges look like printed ink
    if rng.random() < 0.7:
        sigma = float(rng.uniform(0.25, 0.55))
        gray = cv2.GaussianBlur(gray, (3, 3), sigmaX=sigma)

    # Printed ink is dark charcoal rather than pure black
    ink_level = float(rng.uniform(12.0, 48.0))
    gray = ink_level + gray * ((255.0 - ink_level) / 255.0)

    # Paper tint in BGR: warm cream, off-white, or slightly cool white
    warmth = float(rng.uniform(-6.0, 18.0))
    base_white = float(rng.uniform(225.0, 248.0))
    paper_bgr = np.array(
        [
            np.clip(base_white - warmth, 195.0, 252.0),
            np.clip(base_white - 0.3 * warmth, 200.0, 252.0),
            np.clip(base_white + 0.4 * warmth, 205.0, 254.0),
        ],
        dtype=np.float32,
    )

    page = (gray[:, :, None] / 255.0) * paper_bgr[None, None, :]

    # Subtle paper fiber grain
    grain_small = rng.normal(0.0, float(rng.uniform(1.5, 3.5)), size=(h // 4, w // 4, 1)).astype(
        np.float32
    )
    grain = cv2.resize(grain_small, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    page = np.clip(page + grain, 0.0, 255.0).astype(np.uint8)
    return page


# ---------------------------------------------------------------------------
# Stage 2: Background + page placement + geometric warp with inverse map
# ---------------------------------------------------------------------------


def _make_background(h: int, w: int, rng: np.random.Generator) -> NDArray:
    """Generates a realistic surface behind the sheet: dark music stand, wood desk, or fabric."""
    kind = int(rng.integers(0, 3))

    if kind == 0:
        # Dark matte music stand / desk
        base = np.array(
            [rng.uniform(22, 55), rng.uniform(22, 55), rng.uniform(24, 58)], dtype=np.float32
        )
        noise = rng.normal(0.0, 5.0, size=(h // 4, w // 4, 1)).astype(np.float32)
        tex = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        bg = base[None, None, :] + tex
    elif kind == 1:
        # Warm wooden desk / piano surface with directional wood grain
        r = float(rng.uniform(95, 165))
        g = r * float(rng.uniform(0.65, 0.80))
        b = r * float(rng.uniform(0.40, 0.58))
        base = np.array([b, g, r], dtype=np.float32)
        horizontal = rng.random() < 0.5
        small_shape = (h // 4, max(4, w // 64)) if horizontal else (max(4, h // 64), w // 4)
        streaks = rng.normal(0.0, float(rng.uniform(8.0, 18.0)), size=small_shape).astype(
            np.float32
        )
        grain = cv2.resize(streaks, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        bg = base[None, None, :] + grain
    else:
        # Neutral table / cloth / lighter desk
        val = float(rng.uniform(110, 175))
        base = np.array(
            [val + rng.uniform(-10, 10), val + rng.uniform(-8, 8), val + rng.uniform(-10, 10)],
            dtype=np.float32,
        )
        noise = rng.normal(0.0, 6.0, size=(h // 3, w // 3, 1)).astype(np.float32)
        tex = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        bg = base[None, None, :] + tex

    return np.clip(bg, 0.0, 255.0).astype(np.uint8)


def warp_page_onto_background(
    paper_bgr: NDArray,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray, InverseWarp]:
    """
    Places the page onto a textured background with a drop shadow and applies rotation,
    phone-angle perspective tilt, and gentle page curl in a single cv2.remap pass.
    Returns (photo_bgr, inv_warp) where inv_warp.map_point(x, y) maps a point on
    photo_bgr back to flat paper_bgr (or None on the background).
    """
    if rng is None:
        rng = np.random.default_rng()

    h, w = paper_bgr.shape[:2]

    # Random framing margins around the sheet (phone rarely crops flush to all 4 edges)
    pad_l = int(w * rng.uniform(0.02, 0.09)) if rng.random() < 0.85 else 0
    pad_r = int(w * rng.uniform(0.02, 0.09)) if rng.random() < 0.85 else 0
    pad_t = int(h * rng.uniform(0.02, 0.08)) if rng.random() < 0.85 else 0
    pad_b = int(h * rng.uniform(0.02, 0.08)) if rng.random() < 0.85 else 0
    out_w = w + pad_l + pad_r
    out_h = h + pad_t + pad_b

    # Translation placing the flat page inside the canvas
    trans = np.array([[1.0, 0.0, float(pad_l)], [0.0, 1.0, float(pad_t)], [0.0, 0.0, 1.0]])

    # Forward rotation around page center in canvas coordinates
    cx, cy = pad_l + w / 2.0, pad_t + h / 2.0
    angle = float(rng.uniform(-3.0, 3.0)) if rng.random() < 0.8 else 0.0
    rot_2x3 = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_3x3 = np.vstack([rot_2x3, [0.0, 0.0, 1.0]])

    # Forward perspective (top/bottom keystone and/or left/right side-angle tilt)
    src = np.array(
        [[pad_l, pad_t], [pad_l + w, pad_t], [pad_l + w, pad_t + h], [pad_l, pad_t + h]],
        dtype=np.float32,
    )
    dst = src.copy()
    has_perspective = False
    if rng.random() < 0.85:
        has_perspective = True
        keystone = float(rng.uniform(0.01, 0.04)) * w
        if rng.random() < 0.7:
            dst[0, 0] += keystone
            dst[1, 0] -= keystone
        else:
            dst[3, 0] += keystone
            dst[2, 0] -= keystone
    if rng.random() < 0.45:
        has_perspective = True
        side_tilt = float(rng.uniform(0.01, 0.035)) * h
        if rng.random() < 0.5:
            dst[0, 1] += side_tilt
            dst[3, 1] -= side_tilt
        else:
            dst[1, 1] += side_tilt
            dst[2, 1] -= side_tilt
    if has_perspective:
        jitter = float(rng.uniform(0.005, 0.018)) * min(w, h)
        dst += rng.uniform(-jitter, jitter, size=dst.shape).astype(np.float32)
    persp_3x3 = cv2.getPerspectiveTransform(src, dst)

    h_inv = np.linalg.inv(persp_3x3 @ rot_3x3 @ trans).astype(np.float32)

    # Page bend: book-spine curl, arch, or smooth S-wave (exact inverse map preserved)
    bend_kind = -1
    bend_amp = 0.0
    bend_flip = False
    bend_freq = 0.0
    bend_phase = 0.0
    bend_y_slope = 0.0
    if rng.random() < 0.85:
        bend_kind = int(rng.integers(0, 3))
        if bend_kind == 0:
            bend_flip = bool(rng.random() >= 0.5)
            bend_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.012, 0.032) * h)
        elif bend_kind == 1:
            bend_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.010, 0.026) * h)
        else:
            bend_amp = float(rng.uniform(0.008, 0.022) * h)
            bend_freq = float(rng.uniform(0.5, 1.25))
            bend_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        bend_y_slope = float(rng.uniform(-0.35, 0.35))

    inv_warp = InverseWarp(
        h_inv=h_inv,
        src_w=w,
        src_h=h,
        out_w=out_w,
        out_h=out_h,
        bend_kind=bend_kind,
        bend_amp=bend_amp,
        bend_flip=bend_flip,
        bend_freq=bend_freq,
        bend_phase=bend_phase,
        bend_y_slope=bend_y_slope,
    )
    gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))
    map_x, map_y = inv_warp.map_grid(gx, gy)

    # Warp with BORDER_REPLICATE so page edges stay clean when composited over the background
    warped_page = cv2.remap(
        paper_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    in_page = (map_x >= 0) & (map_x < w) & (map_y >= 0) & (map_y < h)
    mask = in_page.astype(np.float32)
    soft_mask = cv2.GaussianBlur(mask, (3, 3), sigmaX=0.6)

    bg = _make_background(out_h, out_w, rng).astype(np.float32)

    # Drop shadow under the paper edge onto the background
    dx = int(rng.integers(-12, 13))
    dy = int(rng.integers(4, 16))
    shifted_mask = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    edge_shadow = cv2.GaussianBlur(shifted_mask, (0, 0), sigmaX=float(rng.uniform(6.0, 14.0)))
    bg *= 1.0 - float(rng.uniform(0.25, 0.50)) * edge_shadow[:, :, None]

    composed = warped_page.astype(np.float32) * soft_mask[:, :, None] + bg * (
        1.0 - soft_mask[:, :, None]
    )

    return np.clip(composed, 0.0, 255.0).astype(np.uint8), inv_warp


# ---------------------------------------------------------------------------
# Stage 3: Phone camera lighting, shadows, optics, sensor noise & JPEG
# ---------------------------------------------------------------------------


def _build_lighting_field(h: int, w: int, rng: np.random.Generator) -> NDArray:
    """
    Computes the smooth combined illumination, cast shadows, vignetting, and white balance
    multiplier at 1/4 resolution and upsamples once to (h, w, 3).
    """
    sh, sw = max(16, h // 4), max(16, w // 4)
    xs = np.linspace(-1.0, 1.0, sw, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, sh, dtype=np.float32)[:, None]

    # 1. Directional ambient illumination gradient
    gx = float(rng.uniform(-0.14, 0.14))
    gy = float(rng.uniform(-0.14, 0.14))
    field = np.clip(1.0 + gx * xs + gy * ys, 0.72, 1.18)[:, :, None]
    field = np.repeat(field, 3, axis=2)

    # 2. Soft cast shadows (hand / phone / music stand)
    if rng.random() < 0.75:
        n_shadows = int(rng.integers(1, 3))
        tint = np.array([0.96, 0.99, 1.03], dtype=np.float32)[None, None, :]
        for _ in range(n_shadows):
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            offset = float(rng.uniform(-0.15, 0.55))
            proj = 0.5 * (np.cos(angle) * xs + np.sin(angle) * ys)
            softness = float(rng.uniform(0.06, 0.22))
            shadow = np.clip((proj - offset) / softness, 0.0, 1.0)
            shadow = shadow * shadow * (3.0 - 2.0 * shadow)
            strength = float(rng.uniform(0.20, 0.48))
            field *= 1.0 - strength * shadow[:, :, None] * tint

    # 2b. Book-spine gutter shadow (narrow dark crease along left or right edge)
    if rng.random() < 0.35:
        on_left = rng.random() < 0.5
        tilt = float(rng.uniform(-0.04, 0.04)) * ys
        dist = (
            ((xs + np.float32(1.0)) * np.float32(0.5))
            if on_left
            else ((np.float32(1.0) - xs) * np.float32(0.5))
        )
        dist = np.clip(dist + tilt, 0.0, 1.0)
        gutter_width = np.float32(rng.uniform(0.04, 0.11))
        gutter_strength = np.float32(rng.uniform(0.25, 0.55))
        gutter = np.exp(-dist / gutter_width)
        field *= np.float32(1.0) - gutter_strength * gutter[:, :, None]

    # 2c. Glossy paper glare / specular lamp highlight
    if rng.random() < 0.30:
        cx = np.float32(rng.uniform(-0.75, 0.75))
        cy = np.float32(rng.uniform(-0.75, 0.75))
        rx = np.float32(rng.uniform(0.20, 0.50))
        ry = np.float32(rng.uniform(0.20, 0.50))
        spot = np.exp(np.float32(-0.5) * (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2))
        glare_strength = np.float32(rng.uniform(0.12, 0.30))
        field += glare_strength * spot[:, :, None]

    # 3. Subtle radial lens vignetting
    if rng.random() < 0.8:
        r2 = xs * xs + ys * ys
        vig_strength = float(rng.uniform(0.06, 0.18))
        vignette = np.clip(1.0 - vig_strength * r2, 0.75, 1.0)
        field *= vignette[:, :, None]

    # 4. White balance / color temperature shift
    wb_shift = float(rng.uniform(-0.07, 0.07))
    wb = np.array([1.0 - wb_shift, 1.0, 1.0 + wb_shift], dtype=np.float32)
    field *= wb[None, None, :]

    field = np.clip(field, 0.45, 1.35)
    return cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_phone_camera_effects(
    photo_bgr: NDArray,
    rng: np.random.Generator | None = None,
) -> NDArray:
    """Makes the composed page+background look like a smartphone photo."""
    if rng is None:
        rng = np.random.default_rng()

    h, w = photo_bgr.shape[:2]

    # 1-4. Smooth lighting, cast shadows, vignetting, and white balance in one pass
    field = _build_lighting_field(h, w, rng)
    img: NDArray = np.clip(photo_bgr.astype(np.float32) * field, 0.0, 255.0).astype(np.uint8)

    # 5. Mild camera defocus blur (kept gentle so staff lines stay readable)
    if rng.random() < 0.65:
        sigma = float(rng.uniform(0.3, 0.8))
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)

    # 6. Exposure / gamma adjustment via 256-entry LUT (much faster than np.power)
    gamma = float(rng.uniform(0.88, 1.15))
    lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0, 0, 255).astype(
        np.uint8
    )
    img = cv2.LUT(img, lut)

    # 7. Phone ISO sensor noise
    noise_sigma = float(rng.uniform(2.0, 6.5))
    luma_noise = rng.normal(0.0, noise_sigma, size=(h, w)).astype(np.int16)
    chroma_small = rng.normal(0.0, noise_sigma * 0.35, size=(h // 4, w // 4, 3)).astype(np.int16)
    chroma_noise = cv2.resize(chroma_small, (w, h), interpolation=cv2.INTER_LINEAR)
    noisy = img.astype(np.int16) + luma_noise[:, :, None] + chroma_noise
    img = np.clip(noisy, 0, 255).astype(np.uint8)

    # 8. Smartphone JPEG compression
    if rng.random() < 0.9:
        quality = int(rng.integers(68, 93))
        ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                img = decoded

    return img


def augment_page(
    flat_bgr: NDArray,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray, InverseWarp]:
    """3-stage phone-photo augmentation returning (photo_bgr, inv_warp)."""
    if rng is None:
        rng = np.random.default_rng()
    paper = _apply_paper_and_ink(flat_bgr, rng)
    composed, inv_warp = warp_page_onto_background(paper, rng)
    photo = apply_phone_camera_effects(composed, rng)
    return photo, inv_warp
