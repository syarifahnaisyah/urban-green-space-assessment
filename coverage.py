
"""Land-cover coverage calculations for Group 7 U-Net."""

import numpy as np

CLASSES = [
    "Building",
    "Road",
    "Water",
    "Bare soil",
    "Vegetation"
]

COLORS = {
    "Building": "#DC143C",
    "Road": "#5A5A5A",
    "Water": "#1E90FF",
    "Bare soil": "#D2B48C",
    "Vegetation": "#228B22"
}

NODATA_COLOR = "#000000"

def class_stats(idx, resolution_m=None):
    """Calculate pixel counts and percentages for five U-Net classes."""

    valid = (idx >= 0) & (idx < 5)
    n = int(valid.sum())

    counts = np.bincount(
        idx[valid].astype(np.int64),
        minlength=5
    )[:5]

    pct = counts / n * 100 if n else np.zeros(5)

    # Only calculate physical area when resolution is confirmed.
    if resolution_m is not None:
        area_m2 = counts * resolution_m ** 2
    else:
        area_m2 = None

    return counts, pct, area_m2, n

def grouped(pct):
    """Calculate combined land-cover indicators."""

    return {
        "Green space %": float(pct[4]),
        "Impervious %": float(pct[0] + pct[1]),
        "Water %": float(pct[2]),
        "Bare soil %": float(pct[3]),
    }

def colorize(idx):
    """Convert class IDs into an RGB segmentation image."""

    palette = np.array(
        [tuple(
            int(COLORS[c][i:i + 2], 16)
            for i in (1, 3, 5)
        ) for c in CLASSES] +
        [(0, 0, 0)],
        dtype=np.uint8
    )

    safe_idx = np.where(
        (idx >= 0) & (idx < 5),
        idx,
        5
    )

    return palette[safe_idx]

def demo_scenes(size=256, block=16, seed=7):
    """Generate synthetic demo scenes."""

    rng = np.random.default_rng(seed)

    demo_data = [
        ("urban_01", "Urban", [.38, .20, .02, .06, .34]),
        ("urban_02", "Urban", [.32, .22, .04, .10, .32]),
        ("urban_03", "Urban", [.46, .18, .01, .04, .31]),
        ("rural_01", "Rural", [.06, .04, .14, .10, .66]),
        ("rural_02", "Rural", [.04, .03, .06, .08, .79]),
        ("rural_03", "Rural", [.10, .05, .20, .08, .57]),
    ]

    scenes = []

    for name, domain, weights in demo_data:
        probabilities = np.array(weights) / sum(weights)

        coarse = rng.choice(
            5,
            size=(size // block, size // block),
            p=probabilities
        )

        idx = np.kron(
            coarse,
            np.ones((block, block), dtype=np.int16)
        )

        scenes.append({
            "name": name,
            "domain": domain,
            "idx": idx
        })

    return scenes