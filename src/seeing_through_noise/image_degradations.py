
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve


# -------------------------
# Helper functions
# -------------------------

# Small shared checks and image operations used by several degradations.

def _rgb(img):
    if not isinstance(img, Image.Image):
        raise TypeError("img must be a PIL.Image.Image")

    return img.convert("RGB")


def _positive(
    name,
    value,
    *,
    allow_zero=False,
):
    valid = value >= 0 if allow_zero else value > 0

    if not valid:
        comparison = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {comparison}")


def _probability(name, value):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


def _resample_order(order):
    if order not in (0, 1, 2, 3, 4, 5):
        raise ValueError(
            "interpolation_order must be an integer from 0 to 5"
        )

    return order


def _remap(
    img,
    source_y,
    source_x,
    interpolation_order,
    boundary_mode,
):
    x = np.asarray(_rgb(img), dtype=np.float32)
    order = _resample_order(interpolation_order)
    result = np.empty_like(x)

    for channel in range(3):
        result[..., channel] = map_coordinates(
            x[..., channel],
            [source_y, source_x],
            order=order,
            mode=boundary_mode,
        )

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Gaussian blur
# -------------------------

# Smooths fine image detail by averaging nearby pixels with a Gaussian filter.

def gaussian_blur(
    img,
    sigma_px=2.0,
):
    _positive("sigma_px", sigma_px, allow_zero=True)

    return _rgb(img).filter(
        ImageFilter.GaussianBlur(radius=float(sigma_px))
    )


# -------------------------
# Motion blur
# -------------------------

# Builds a directional blur kernel to imitate camera or object movement during exposure.

def motion_blur(
    img,
    length_px=15.0,
    angle_deg=0.0,
    kernel_width_px=1.0,
):
    _positive("length_px", length_px)
    _positive("kernel_width_px", kernel_width_px)

    size = max(3, int(np.ceil(length_px)) | 1)
    center = (size - 1) / 2
    theta = np.deg2rad(angle_deg)
    half = max((length_px - 1) / 2, 0.5)
    dx = half * np.cos(theta)
    dy = half * np.sin(theta)

    # Draw the motion path at a larger scale so the blur kernel stays smooth.
    scale = 8
    canvas = Image.new(
        "L",
        (size * scale, size * scale),
        0,
    )
    draw = ImageDraw.Draw(canvas)

    draw.line(
        (
            (center - dx) * scale,
            (center - dy) * scale,
            (center + dx) * scale,
            (center + dy) * scale,
        ),
        fill=255,
        width=max(
            1,
            int(round(kernel_width_px * scale)),
        ),
    )

    canvas = canvas.resize(
        (size, size),
        Image.Resampling.LANCZOS,
    )

    kernel = np.asarray(canvas, dtype=np.float32)
    total = float(kernel.sum())

    if total == 0:
        return _rgb(img).copy()

    kernel /= total

    x = np.asarray(_rgb(img), dtype=np.float32)
    result = np.empty_like(x)
    padding = size // 2

    for channel in range(3):
        padded = np.pad(
            x[..., channel],
            padding,
            mode="reflect",
        )
        result[..., channel] = fftconvolve(
            padded,
            kernel,
            mode="valid",
        )

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Zoom blur
# -------------------------

# Averages progressively enlarged copies of the image to create radial blur.

def zoom_blur(
    img,
    zoom_factor=1.15,
    samples=20,
    center=None,
):
    if zoom_factor < 1:
        raise ValueError("zoom_factor must be at least 1")

    if samples < 2:
        raise ValueError("samples must be at least 2")

    source = _rgb(img)
    width, height = source.size

    if center is None:
        cx = (width - 1) / 2
        cy = (height - 1) / 2
    else:
        cx, cy = center

    if not (0 <= cx < width and 0 <= cy < height):
        raise ValueError("center must lie inside the image")

    # Each zoomed version is added here before the final average is calculated.
    accumulated = np.zeros(
        (height, width, 3),
        dtype=np.float64,
    )

    zoom_values = np.linspace(
        1.0,
        float(zoom_factor),
        int(samples),
    )

    for zoom in zoom_values:
        new_size = (
            max(width, int(round(width * zoom))),
            max(height, int(round(height * zoom))),
        )

        enlarged = source.resize(
            new_size,
            Image.Resampling.BICUBIC,
        )

        scaled_cx = cx * zoom
        scaled_cy = cy * zoom

        left = int(round(scaled_cx - cx))
        top = int(round(scaled_cy - cy))

        frame = enlarged.crop(
            (
                left,
                top,
                left + width,
                top + height,
            )
        )

        accumulated += np.asarray(
            frame,
            dtype=np.float64,
        )

    result = accumulated / samples

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Glass blur
# -------------------------

# Blurs the image, randomly swaps nearby pixels, then blurs it again.

def glass_blur(
    img,
    displacement_px=3,
    swap_passes=2,
    preblur_sigma_px=1.0,
    postblur_sigma_px=0.7,
    seed=None,
):
    if displacement_px < 1:
        raise ValueError(
            "displacement_px must be at least 1"
        )

    if swap_passes < 1:
        raise ValueError(
            "swap_passes must be at least 1"
        )

    _positive(
        "preblur_sigma_px",
        preblur_sigma_px,
        allow_zero=True,
    )
    _positive(
        "postblur_sigma_px",
        postblur_sigma_px,
        allow_zero=True,
    )

    rng = np.random.default_rng(seed)
    source = gaussian_blur(
        img,
        preblur_sigma_px,
    )

    x = np.asarray(
        source,
        dtype=np.uint8,
    ).copy()

    height, width = x.shape[:2]
    margin = int(displacement_px)

    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError(
            "displacement_px is too large for this image"
        )

    # Randomly exchange pixels with nearby positions to create the glass-like distortion.
    for _ in range(int(swap_passes)):
        for row in range(
            margin,
            height - margin,
        ):
            offsets = rng.integers(
                -margin,
                margin + 1,
                size=(width - 2 * margin, 2),
            )

            for index, col in enumerate(
                range(margin, width - margin)
            ):
                dr, dc = offsets[index]
                other_row = row + int(dr)
                other_col = col + int(dc)

                temporary = x[row, col].copy()
                x[row, col] = x[other_row, other_col]
                x[other_row, other_col] = temporary

    result = Image.fromarray(x, "RGB")

    return gaussian_blur(
        result,
        postblur_sigma_px,
    )


# -------------------------
# Poisson noise
# -------------------------

# Adds photon shot noise. Lower photon counts produce stronger visible noise.

def poisson_noise(
    img,
    peak_photons=30.0,
    seed=None,
):
    _positive("peak_photons", peak_photons)

    rng = np.random.default_rng(seed)
    x = (
        np.asarray(
            _rgb(img),
            dtype=np.float32,
        )
        / 255.0
    )

    noisy = (
        rng.poisson(x * float(peak_photons))
        / float(peak_photons)
    )

    return Image.fromarray(
        np.clip(noisy * 255, 0, 255).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Defective sensor
# -------------------------

# Simulates dead, hot, and stuck pixels together with row, column, and dark-current defects.

def defective_sensor(
    img,
    dead_pixel_rate=0.002,
    hot_pixel_rate=0.002,
    stuck_pixel_rate=0.001,
    row_defect_rate=0.0,
    column_defect_rate=0.0,
    hot_pixel_intensity=1.0,
    dark_current_strength=0.0,
    exposure_scale=1.0,
    temperature_scale=1.0,
    profile_seed=20260725,
):
    probability_parameters = (
        ("dead_pixel_rate", dead_pixel_rate),
        ("hot_pixel_rate", hot_pixel_rate),
        ("stuck_pixel_rate", stuck_pixel_rate),
        ("row_defect_rate", row_defect_rate),
        ("column_defect_rate", column_defect_rate),
    )

    for name, value in probability_parameters:
        _probability(name, value)

    _positive(
        "hot_pixel_intensity",
        hot_pixel_intensity,
        allow_zero=True,
    )
    _positive(
        "dark_current_strength",
        dark_current_strength,
        allow_zero=True,
    )
    _positive(
        "exposure_scale",
        exposure_scale,
    )
    _positive(
        "temperature_scale",
        temperature_scale,
    )

    x = np.asarray(
        _rgb(img),
        dtype=np.float32,
    ).copy()

    height, width = x.shape[:2]
    rng = np.random.default_rng(
        int(profile_seed)
    )

    # The same seeded sensor profile is used to choose defective pixels and lines.
    dead_mask = (
        rng.random((height, width))
        < dead_pixel_rate
    )
    hot_mask = (
        rng.random((height, width))
        < hot_pixel_rate
    )
    stuck_mask = (
        rng.random((height, width))
        < stuck_pixel_rate
    )

    stuck_values = rng.uniform(
        0,
        255,
        size=(height, width, 3),
    )

    dark_pattern = rng.normal(
        0,
        1,
        size=(height, width, 1),
    )
    dark_pattern = gaussian_filter(
        dark_pattern,
        sigma=(1.2, 1.2, 0),
        mode="reflect",
    )

    dark_signal = (
        dark_current_strength
        * exposure_scale
        * temperature_scale
    )

    x += (
        np.maximum(dark_pattern, 0)
        * dark_signal
    )

    row_selector = rng.random(height)
    column_selector = rng.random(width)

    defective_rows = (
        row_selector < row_defect_rate
    )
    defective_columns = (
        column_selector < column_defect_rate
    )

    row_offsets = rng.uniform(
        -90,
        40,
        size=height,
    )
    column_offsets = rng.uniform(
        -90,
        40,
        size=width,
    )

    x[defective_rows] = (
        x[defective_rows] * 0.35
        + row_offsets[defective_rows, None, None]
    )

    x[:, defective_columns] = (
        x[:, defective_columns] * 0.35
        + column_offsets[
            None,
            defective_columns,
            None,
        ]
    )

    hot_value = np.clip(
        255
        * hot_pixel_intensity
        * exposure_scale
        * temperature_scale,
        0,
        255,
    )

    x[dead_mask] = 0
    x[hot_mask] = hot_value
    x[stuck_mask] = stuck_values[stuck_mask]

    return Image.fromarray(
        np.clip(x, 0, 255).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Fog
# -------------------------

# Mixes the image with atmospheric light using a spatially varying transmission map.

def fog(
    img,
    transmission=0.65,
    atmospheric_light=(
        245,
        247,
        250,
    ),
    variation_scale_px=100.0,
    variation_strength=0.12,
    blur_sigma_px=0.5,
    depth_map=None,
    seed=None,
):
    if not 0 < transmission <= 1:
        raise ValueError(
            "transmission must be greater than 0 and at most 1"
        )

    _positive(
        "variation_scale_px",
        variation_scale_px,
    )
    _probability(
        "variation_strength",
        variation_strength,
    )
    _positive(
        "blur_sigma_px",
        blur_sigma_px,
        allow_zero=True,
    )

    atmosphere = np.asarray(
        atmospheric_light,
        dtype=np.float32,
    )

    if (
        atmosphere.shape != (3,)
        or np.any(
            (atmosphere < 0)
            | (atmosphere > 255)
        )
    ):
        raise ValueError(
            "atmospheric_light must contain "
            "three values from 0 to 255"
        )

    x = np.asarray(
        _rgb(img),
        dtype=np.float32,
    )

    height, width = x.shape[:2]
    rng = np.random.default_rng(seed)

    if depth_map is None:
        base = np.full(
            (height, width),
            float(transmission),
            dtype=np.float32,
        )
    else:
        if isinstance(depth_map, Image.Image):
            depth = (
                np.asarray(
                    depth_map.convert("L"),
                    dtype=np.float32,
                )
                / 255.0
            )
        else:
            depth = np.asarray(
                depth_map,
                dtype=np.float32,
            )

        if depth.shape != (height, width):
            raise ValueError(
                "depth_map must match the image "
                "height and width"
            )

        if np.any(
            (depth < 0)
            | (depth > 1)
        ):
            raise ValueError(
                "depth_map values must be between 0 and 1"
            )

        optical_depth = -np.log(
            float(transmission)
        )
        base = np.exp(
            -optical_depth * depth
        )

    # Smooth random noise makes the fog density vary gradually across the image.
    texture = rng.normal(
        size=(height, width)
    ).astype(np.float32)

    texture = gaussian_filter(
        texture,
        sigma=max(
            1.0,
            variation_scale_px / 4,
        ),
        mode="reflect",
    )

    maximum = float(
        np.max(np.abs(texture))
    )

    if maximum > 0:
        texture /= maximum

    transmission_map = np.clip(
        base
        + texture * float(variation_strength),
        0.01,
        1.0,
    )

    result = (
        x * transmission_map[..., None]
        + atmosphere[None, None, :]
        * (1 - transmission_map[..., None])
    )

    output = Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8),
        "RGB",
    )

    return gaussian_blur(
        output,
        blur_sigma_px,
    )


# -------------------------
# Wet lens contamination
# -------------------------

# Creates droplets and streaks that refract, blur, darken, and brighten parts of the image.

def wet_lens_contamination(
    img,
    droplet_count=20,
    droplet_radius_range_px=(8.0, 35.0),
    refraction_strength_px=6.0,
    droplet_blur_sigma_px=2.5,
    edge_darkening=0.15,
    highlight_strength=0.25,
    streak_probability=0.1,
    streak_length_range_px=(20.0, 100.0),
    haze_opacity=0.05,
    seed=None,
):
    if droplet_count < 0:
        raise ValueError(
            "droplet_count must be non-negative"
        )

    radius_min, radius_max = (
        droplet_radius_range_px
    )
    streak_min, streak_max = (
        streak_length_range_px
    )

    if not 0 < radius_min <= radius_max:
        raise ValueError(
            "droplet_radius_range_px must "
            "be positive and ordered"
        )

    if not 0 <= streak_min <= streak_max:
        raise ValueError(
            "streak_length_range_px must be ordered"
        )

    _positive(
        "refraction_strength_px",
        refraction_strength_px,
        allow_zero=True,
    )
    _positive(
        "droplet_blur_sigma_px",
        droplet_blur_sigma_px,
        allow_zero=True,
    )
    _probability(
        "edge_darkening",
        edge_darkening,
    )
    _probability(
        "highlight_strength",
        highlight_strength,
    )
    _probability(
        "streak_probability",
        streak_probability,
    )
    _probability(
        "haze_opacity",
        haze_opacity,
    )

    source = np.asarray(
        _rgb(img),
        dtype=np.float32,
    )

    height, width = source.shape[:2]
    rng = np.random.default_rng(seed)

    # These arrays describe how droplets bend the image and where their visual effects appear.
    displacement_x = np.zeros(
        (height, width),
        dtype=np.float32,
    )
    displacement_y = np.zeros(
        (height, width),
        dtype=np.float32,
    )
    droplet_mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )
    rim_mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )
    highlight_mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    # Build each droplet or streak separately and add it to the shared masks.
    for _ in range(int(droplet_count)):
        radius = float(
            rng.uniform(
                radius_min,
                radius_max,
            )
        )

        center_x = float(
            rng.uniform(
                -radius * 0.2,
                width + radius * 0.2,
            )
        )
        center_y = float(
            rng.uniform(
                -radius * 0.2,
                height + radius * 0.2,
            )
        )

        is_streak = (
            rng.random()
            < streak_probability
        )

        if is_streak:
            streak_length = float(
                rng.uniform(
                    streak_min,
                    streak_max,
                )
            )
            radius_x = max(
                radius * 0.45,
                1.0,
            )
            radius_y = (
                radius
                + streak_length * 0.5
            )
            center_y += (
                streak_length * 0.25
            )
        else:
            radius_x = (
                radius
                * float(
                    rng.uniform(0.8, 1.2)
                )
            )
            radius_y = (
                radius
                * float(
                    rng.uniform(0.85, 1.35)
                )
            )

        left = max(
            0,
            int(
                np.floor(
                    center_x
                    - radius_x
                    - 2
                )
            ),
        )
        right = min(
            width,
            int(
                np.ceil(
                    center_x
                    + radius_x
                    + 2
                )
            ),
        )
        top = max(
            0,
            int(
                np.floor(
                    center_y
                    - radius_y
                    - 2
                )
            ),
        )
        bottom = min(
            height,
            int(
                np.ceil(
                    center_y
                    + radius_y
                    + 2
                )
            ),
        )

        if left >= right or top >= bottom:
            continue

        yy, xx = np.meshgrid(
            np.arange(top, bottom),
            np.arange(left, right),
            indexing="ij",
        )

        normalized_x = (
            (xx - center_x)
            / radius_x
        )
        normalized_y = (
            (yy - center_y)
            / radius_y
        )

        radius_squared = (
            normalized_x**2
            + normalized_y**2
        )

        inside = radius_squared <= 1.0

        body = np.clip(
            1.0 - radius_squared,
            0,
            1,
        ) ** 0.65
        body *= inside

        rim = np.exp(
            -(
                (
                    np.sqrt(radius_squared)
                    - 0.88
                )
                / 0.09
            )
            ** 2
        )
        rim *= inside

        local_x = slice(left, right)
        local_y = slice(top, bottom)

        droplet_mask[
            local_y,
            local_x,
        ] = np.maximum(
            droplet_mask[
                local_y,
                local_x,
            ],
            body,
        )

        rim_mask[
            local_y,
            local_x,
        ] = np.maximum(
            rim_mask[
                local_y,
                local_x,
            ],
            rim,
        )

        displacement_x[
            local_y,
            local_x,
        ] += (
            -normalized_x
            * body
            * refraction_strength_px
        )

        displacement_y[
            local_y,
            local_x,
        ] += (
            -normalized_y
            * body
            * refraction_strength_px
        )

        highlight = np.exp(
            -(
                (
                    (normalized_x + 0.35)
                    / 0.22
                )
                ** 2
                + (
                    (normalized_y + 0.38)
                    / 0.18
                )
                ** 2
            )
        )
        highlight *= inside

        highlight_mask[
            local_y,
            local_x,
        ] = np.maximum(
            highlight_mask[
                local_y,
                local_x,
            ],
            highlight,
        )

    yy, xx = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )

    source_y = yy + displacement_y
    source_x = xx + displacement_x

    # Remap the source pixels through the combined droplet displacement field.
    refracted = np.empty_like(source)

    for channel in range(3):
        refracted[
            ...,
            channel,
        ] = map_coordinates(
            source[..., channel],
            [source_y, source_x],
            order=1,
            mode="reflect",
        )

    if droplet_blur_sigma_px > 0:
        blurred = gaussian_filter(
            refracted,
            sigma=(
                droplet_blur_sigma_px,
                droplet_blur_sigma_px,
                0,
            ),
            mode="reflect",
        )
    else:
        blurred = refracted

    mask = np.clip(
        droplet_mask[..., None],
        0,
        1,
    )

    result = (
        source * (1 - mask)
        + blurred * mask
    )

    result *= (
        1.0
        - rim_mask[..., None]
        * edge_darkening
    )

    result += (
        highlight_mask[..., None]
        * 255
        * highlight_strength
    )

    result = (
        result * (1 - haze_opacity)
        + 235 * haze_opacity
    )

    return Image.fromarray(
        np.clip(
            result,
            0,
            255,
        ).astype(np.uint8),
        "RGB",
    )


# -------------------------
# JPEG compression
# -------------------------

# Saves the image through JPEG in memory and loads it back to introduce compression artifacts.

def jpeg_compression(
    img,
    quality=30,
    chroma_subsampling=2,
):
    if not 1 <= quality <= 95:
        raise ValueError(
            "quality must be an integer from 1 to 95"
        )

    if chroma_subsampling not in (0, 1, 2):
        raise ValueError(
            "chroma_subsampling must be 0, 1, or 2"
        )

    buffer = BytesIO()

    _rgb(img).save(
        buffer,
        format="JPEG",
        quality=int(quality),
        subsampling=int(chroma_subsampling),
    )

    buffer.seek(0)

    with Image.open(buffer) as compressed:
        result = compressed.convert("RGB")
        result.load()

    return result


# -------------------------
# Pixelation
# -------------------------

# Reduces spatial resolution and enlarges the result back with nearest-neighbour sampling.

def pixelation(
    img,
    block_width_px=12,
    block_height_px=None,
    downsample_filter="box",
):
    if block_width_px < 1:
        raise ValueError(
            "block_width_px must be at least 1"
        )

    if block_height_px is None:
        block_height_px = block_width_px

    if block_height_px < 1:
        raise ValueError(
            "block_height_px must be at least 1"
        )

    filters = {
        "nearest": Image.Resampling.NEAREST,
        "box": Image.Resampling.BOX,
        "bilinear": Image.Resampling.BILINEAR,
    }

    if downsample_filter not in filters:
        raise ValueError(
            "downsample_filter must be "
            "nearest, box, or bilinear"
        )

    source = _rgb(img)
    width, height = source.size

    small_size = (
        max(
            1,
            int(
                np.ceil(
                    width / block_width_px
                )
            ),
        ),
        max(
            1,
            int(
                np.ceil(
                    height / block_height_px
                )
            ),
        ),
    )

    small = source.resize(
        small_size,
        filters[downsample_filter],
    )

    return small.resize(
        (width, height),
        Image.Resampling.NEAREST,
    )

# -------------------------
# Color quantization
# -------------------------

# Reduces the number of available colour values in each channel and can add ordered dithering.

def color_quantization(
    img,
    red_levels=256,
    green_levels=256,
    blue_levels=256,
    gamma=2.2,
    dither_strength=0.0,
):
    channel_levels = (
        red_levels,
        green_levels,
        blue_levels,
    )

    for parameter_name, level_count in zip(
        (
            "red_levels",
            "green_levels",
            "blue_levels",
        ),
        channel_levels,
    ):
        if (
            not isinstance(level_count, int)
            or isinstance(level_count, bool)
        ):
            raise TypeError(
                f"{parameter_name} must be an integer."
            )

        if not 2 <= level_count <= 256:
            raise ValueError(
                f"{parameter_name} must be between "
                "2 and 256."
            )

    _positive(
        "gamma",
        gamma,
    )

    _probability(
        "dither_strength",
        dither_strength,
    )

    source_image = _rgb(img)

    # Preserve an exact clean image when all 8-bit levels are available
    # and dithering is disabled.
    if (
        red_levels == 256
        and green_levels == 256
        and blue_levels == 256
        and dither_strength == 0
    ):
        return source_image.copy()

    image_array = (
        np.asarray(
            source_image,
            dtype=np.float32,
        )
        / 255.0
    )

    height, width = image_array.shape[:2]

    # Deterministic 8 x 8 Bayer matrix. Unlike random noise, this pattern
    # produces identical results whenever the same parameters are used.
    # A fixed Bayer pattern spreads quantization error without adding random noise.
    bayer_matrix = np.array(
        [
            [0, 48, 12, 60, 3, 51, 15, 63],
            [32, 16, 44, 28, 35, 19, 47, 31],
            [8, 56, 4, 52, 11, 59, 7, 55],
            [40, 24, 36, 20, 43, 27, 39, 23],
            [2, 50, 14, 62, 1, 49, 13, 61],
            [34, 18, 46, 30, 33, 17, 45, 29],
            [10, 58, 6, 54, 9, 57, 5, 53],
            [42, 26, 38, 22, 41, 25, 37, 21],
        ],
        dtype=np.float32,
    )

    # Convert the Bayer values into a centered range of approximately
    # -0.5 to 0.5.
    bayer_matrix = (
        (bayer_matrix + 0.5)
        / 64.0
        - 0.5
    )

    tiled_dither = np.tile(
        bayer_matrix,
        (
            int(np.ceil(height / 8)),
            int(np.ceil(width / 8)),
        ),
    )[:height, :width]

    # Transform into a gamma-controlled working space. This lets the
    # quantization redistribute levels differently between shadows and
    # highlights while remaining deterministic.
    working_array = np.power(
        np.clip(
            image_array,
            0.0,
            1.0,
        ),
        float(gamma),
    )

    quantized_array = np.empty_like(
        working_array
    )

    # Quantize red, green, and blue independently because each can use a different level count.
    for channel_index, level_count in enumerate(
        channel_levels
    ):
        channel = working_array[
            ...,
            channel_index,
        ].copy()

        quantization_step = (
            1.0
            / (level_count - 1)
        )

        if dither_strength > 0:
            channel += (
                tiled_dither
                * quantization_step
                * float(dither_strength)
            )

        channel = np.clip(
            channel,
            0.0,
            1.0,
        )

        quantized_array[
            ...,
            channel_index,
        ] = (
            np.round(
                channel
                * (level_count - 1)
            )
            / (level_count - 1)
        )

    restored_array = np.power(
        np.clip(
            quantized_array,
            0.0,
            1.0,
        ),
        1.0 / float(gamma),
    )

    output_array = np.clip(
        restored_array * 255.0,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(
        output_array,
        "RGB",
    )

# -------------------------
# Chromatic aberration
# -------------------------

# Separately shifts the red and blue channels to imitate colour fringing.

def chromatic_aberration(
    img,
    red_shift_px=(2.0, 0.0),
    blue_shift_px=(-2.0, 0.0),
    radial_coefficient=0.0,
    optical_center=None,
    interpolation_order=1,
    boundary_mode="reflect",
):
    x = np.asarray(
        _rgb(img),
        dtype=np.float32,
    )

    height, width = x.shape[:2]

    if optical_center is None:
        cx = (width - 1) / 2
        cy = (height - 1) / 2
    else:
        cx, cy = optical_center

    if not (0 <= cx < width and 0 <= cy < height):
        raise ValueError(
            "optical_center must lie inside the image"
        )

    order = _resample_order(
        interpolation_order
    )

    yy, xx = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )

    norm_x = (
        (xx - cx)
        / max(
            cx,
            width - 1 - cx,
            1,
        )
    )
    norm_y = (
        (yy - cy)
        / max(
            cy,
            height - 1 - cy,
            1,
        )
    )

    radius_squared = (
        norm_x**2
        + norm_y**2
    )

    result = x.copy()

    # Green stays unchanged while red and blue receive separate shifts.
    channel_settings = (
        (
            0,
            red_shift_px,
            1.0,
        ),
        (
            2,
            blue_shift_px,
            -1.0,
        ),
    )

    for (
        channel,
        shift,
        radial_sign,
    ) in channel_settings:
        shift_x, shift_y = shift

        scale = (
            1
            + radial_sign
            * radial_coefficient
            * radius_squared
        )

        source_x = (
            cx
            + (xx - cx) * scale
            - shift_x
        )
        source_y = (
            cy
            + (yy - cy) * scale
            - shift_y
        )

        result[
            ...,
            channel,
        ] = map_coordinates(
            x[..., channel],
            [source_y, source_x],
            order=order,
            mode=boundary_mode,
        )

    return Image.fromarray(
        np.clip(
            result,
            0,
            255,
        ).astype(np.uint8),
        "RGB",
    )


# -------------------------
# Elastic transform
# -------------------------

# Warps the image using smooth random horizontal and vertical displacement fields.

def elastic_transform(
    img,
    displacement_std_px=8.0,
    smoothness_sigma_px=20.0,
    interpolation_order=1,
    boundary_mode="reflect",
    seed=None,
):
    _positive(
        "displacement_std_px",
        displacement_std_px,
        allow_zero=True,
    )
    _positive(
        "smoothness_sigma_px",
        smoothness_sigma_px,
    )

    rng = np.random.default_rng(seed)
    width, height = _rgb(img).size

    # Start with random displacement and smooth it so neighbouring pixels move together.
    dx = gaussian_filter(
        rng.normal(
            size=(height, width)
        ),
        sigma=smoothness_sigma_px,
        mode="reflect",
    )
    dy = gaussian_filter(
        rng.normal(
            size=(height, width)
        ),
        sigma=smoothness_sigma_px,
        mode="reflect",
    )

    for field in (dx, dy):
        standard_deviation = float(
            field.std()
        )

        if standard_deviation > 0:
            field *= (
                displacement_std_px
                / standard_deviation
            )

    yy, xx = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )

    return _remap(
        img,
        yy + dy,
        xx + dx,
        interpolation_order,
        boundary_mode,
    )


# -------------------------
# Ripple distortion
# -------------------------

# Warps the image with sinusoidal horizontal and vertical displacement.

def ripple_distortion(
    img,
    amplitude_x_px=8.0,
    amplitude_y_px=8.0,
    wavelength_x_px=80.0,
    wavelength_y_px=80.0,
    phase_x_rad=0.0,
    phase_y_rad=0.0,
    interpolation_order=1,
    boundary_mode="reflect",
):
    _positive(
        "amplitude_x_px",
        amplitude_x_px,
        allow_zero=True,
    )
    _positive(
        "amplitude_y_px",
        amplitude_y_px,
        allow_zero=True,
    )
    _positive(
        "wavelength_x_px",
        wavelength_x_px,
    )
    _positive(
        "wavelength_y_px",
        wavelength_y_px,
    )

    width, height = _rgb(img).size

    yy, xx = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )

    # Horizontal and vertical coordinates follow separate sine waves.
    source_x = (
        xx
        + amplitude_x_px
        * np.sin(
            2
            * np.pi
            * yy
            / wavelength_y_px
            + phase_x_rad
        )
    )

    source_y = (
        yy
        + amplitude_y_px
        * np.sin(
            2
            * np.pi
            * xx
            / wavelength_x_px
            + phase_y_rad
        )
    )

    return _remap(
        img,
        source_y,
        source_x,
        interpolation_order,
        boundary_mode,
    )


# -------------------------
# Rolling shutter
# -------------------------

# Moves scan lines by different amounts to imitate sequential sensor readout during motion.

def rolling_shutter(
    img,
    linear_skew_px=10.0,
    wobble_amplitude_px=8.0,
    wobble_cycles=2.0,
    phase_rad=0.0,
    readout_axis="vertical",
    interpolation_order=1,
    boundary_mode="reflect",
):
    _positive(
        "wobble_amplitude_px",
        wobble_amplitude_px,
        allow_zero=True,
    )
    _positive(
        "wobble_cycles",
        wobble_cycles,
        allow_zero=True,
    )

    if readout_axis not in (
        "vertical",
        "horizontal",
    ):
        raise ValueError(
            "readout_axis must be "
            "vertical or horizontal"
        )

    width, height = _rgb(img).size

    yy, xx = np.meshgrid(
        np.arange(height),
        np.arange(width),
        indexing="ij",
    )

    # The shift grows along the selected sensor readout direction.
    if readout_axis == "vertical":
        progress = (
            yy
            / max(height - 1, 1)
        )

        shift = (
            linear_skew_px * progress
            + wobble_amplitude_px
            * np.sin(
                2
                * np.pi
                * wobble_cycles
                * progress
                + phase_rad
            )
        )

        source_x = xx - shift
        source_y = yy
    else:
        progress = (
            xx
            / max(width - 1, 1)
        )

        shift = (
            linear_skew_px * progress
            + wobble_amplitude_px
            * np.sin(
                2
                * np.pi
                * wobble_cycles
                * progress
                + phase_rad
            )
        )

        source_x = xx
        source_y = yy - shift

    return _remap(
        img,
        source_y,
        source_x,
        interpolation_order,
        boundary_mode,
    )


# -------------------------
# Codec packet loss
# -------------------------

# Groups macroblocks into packets, drops selected packets, and reconstructs the missing regions.

def codec_packet_loss(
    img,
    macroblock_size=16,
    packet_loss_rate=0.1,
    blocks_per_packet=8,
    burst_length=2,
    channel_mode="all",
    concealment_mode="neighbor",
    scan_order="raster",
    seed=None,
):
    if macroblock_size < 2:
        raise ValueError(
            "macroblock_size must be at least 2"
        )

    _probability(
        "packet_loss_rate",
        packet_loss_rate,
    )

    if blocks_per_packet < 1:
        raise ValueError(
            "blocks_per_packet must be at least 1"
        )

    if burst_length < 1:
        raise ValueError(
            "burst_length must be at least 1"
        )

    if channel_mode not in (
        "all",
        "luma",
        "chroma",
    ):
        raise ValueError(
            "channel_mode must be "
            "all, luma, or chroma"
        )

    if concealment_mode not in (
        "neighbor",
        "previous",
        "gray",
        "black",
    ):
        raise ValueError(
            "concealment_mode must be "
            "neighbor, previous, gray, or black"
        )

    if scan_order not in (
        "raster",
        "column",
    ):
        raise ValueError(
            "scan_order must be raster or column"
        )

    source_image = _rgb(img)

    if channel_mode in ("luma", "chroma"):
        working_image = source_image.convert(
            "YCbCr"
        )
    else:
        working_image = source_image

    source = np.asarray(
        working_image,
        dtype=np.uint8,
    )
    result = source.copy()

    height, width = source.shape[:2]
    rng = np.random.default_rng(seed)

    row_count = int(
        np.ceil(
            height / macroblock_size
        )
    )
    column_count = int(
        np.ceil(
            width / macroblock_size
        )
    )

    # Divide the image into codec-style macroblocks and arrange them in scan order.
    blocks = [
        (row, column)
        for row in range(row_count)
        for column in range(column_count)
    ]

    if scan_order == "column":
        blocks.sort(
            key=lambda block: (
                block[1],
                block[0],
            )
        )

    # Consecutive blocks are grouped into packets before packet loss is sampled.
    packets = [
        blocks[
            index:
            index + blocks_per_packet
        ]
        for index in range(
            0,
            len(blocks),
            blocks_per_packet,
        )
    ]

    base_loss_values = rng.random(
        len(packets)
    )
    lost_packets = (
        base_loss_values
        < packet_loss_rate
    )

    burst_mask = lost_packets.copy()

    for packet_index in np.flatnonzero(
        lost_packets
    ):
        stop = min(
            len(packets),
            packet_index + burst_length,
        )
        burst_mask[
            packet_index:stop
        ] = True

    lost_blocks = {
        block
        for packet_index, packet
        in enumerate(packets)
        if burst_mask[packet_index]
        for block in packet
    }

    channel_indices = {
        "all": (0, 1, 2),
        "luma": (0,),
        "chroma": (1, 2),
    }[channel_mode]

    previous_region = None

    # Replace blocks belonging to lost packets using the selected concealment strategy.
    for block_row, block_column in blocks:
        top = (
            block_row
            * macroblock_size
        )
        left = (
            block_column
            * macroblock_size
        )
        bottom = min(
            top + macroblock_size,
            height,
        )
        right = min(
            left + macroblock_size,
            width,
        )

        region = np.s_[
            top:bottom,
            left:right,
        ]

        if (
            block_row,
            block_column,
        ) not in lost_blocks:
            previous_region = (
                result[region].copy()
            )
            continue

        block_height = bottom - top
        block_width = right - left

        replacement_shape = (
            block_height,
            block_width,
            3,
        )

        if concealment_mode == "black":
            replacement = np.zeros(
                replacement_shape,
                dtype=np.uint8,
            )
        elif concealment_mode == "gray":
            replacement = np.full(
                replacement_shape,
                128,
                dtype=np.uint8,
            )
        elif (
            concealment_mode == "previous"
            and previous_region is not None
        ):
            replacement = np.resize(
                previous_region,
                replacement_shape,
            )
        else:
            candidates = []

            if left >= macroblock_size:
                candidates.append(
                    result[
                        top:bottom,
                        left - macroblock_size:left,
                    ]
                )

            if top >= macroblock_size:
                candidates.append(
                    result[
                        top - macroblock_size:top,
                        left:right,
                    ]
                )

            if candidates:
                resized_candidates = [
                    np.resize(
                        candidate,
                        replacement_shape,
                    ).astype(np.float32)
                    for candidate in candidates
                ]

                replacement = np.mean(
                    resized_candidates,
                    axis=0,
                ).astype(np.uint8)
            else:
                replacement = np.full(
                    replacement_shape,
                    128,
                    dtype=np.uint8,
                )

        for channel in channel_indices:
            result[
                region
            ][
                ...,
                channel,
            ] = replacement[
                ...,
                channel,
            ]

        previous_region = (
            result[region].copy()
        )

    output = Image.fromarray(
        result,
        working_image.mode,
    )

    return output.convert("RGB")


# -------------------------
# Available degradations
# -------------------------

__all__ = [
    "gaussian_blur",
    "motion_blur",
    "zoom_blur",
    "glass_blur",
    "poisson_noise",
    "defective_sensor",
    "fog",
    "wet_lens_contamination",
    "jpeg_compression",
    "pixelation",
    "color_quantization",
    "chromatic_aberration",
    "elastic_transform",
    "ripple_distortion",
    "rolling_shutter",
    "codec_packet_loss",
]