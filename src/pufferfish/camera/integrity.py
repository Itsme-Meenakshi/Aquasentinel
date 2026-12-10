"""Image inspection and connected groups for dataset preparation."""
from collections import defaultdict
import hashlib

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff", ".ppm", ".pgm"}


def inspect_image(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb.size
        sample = np.asarray(rgb.resize((32, 32)), dtype=float)
        gray = np.asarray(rgb.convert("L").resize((32, 32)), dtype=float)
    coeff = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    median = np.median(coeff)
    bits = "".join("1" if value > median else "0" for value in coeff)
    return dict(sha256=digest, phash=f"{int(bits, 2):016x}", width=width,
                height=height, brightness=round(float(gray.mean()), 3),
                **dict(zip(("red", "green", "blue"), sample.mean(axis=(0, 1)).round(3))))


def groups(rows, distance=8, metadata=True):
    """Connect exact, perceptual and provenance matches transitively."""
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    keys = {}
    hashes = {}
    for i, row in enumerate(rows):
        fields = ["sha256"]
        if metadata:
            fields += ["observation_id", "trip_id", "photographer", "video_id", "group_id"]
        for field in fields:
            value = str(row.get(field, "") or "").strip().casefold()
            if value:
                j = keys.setdefault((field, value), i)
                parent[root(i)] = root(j)
        if row.get("phash"):
            value = int(row["phash"], 16)
            for other, j in hashes.items():
                if (value ^ other).bit_count() <= distance:
                    parent[root(i)] = root(j)
            hashes.setdefault(value, i)
    result = defaultdict(list)
    for i in range(len(rows)):
        result[root(i)].append(i)
    return list(result.values())
