import os
import cv2
import numpy as np
from numpy import fft


def get_directional_features(Fmag):
    ydim, xdim = Fmag.shape
    y, x = np.indices((ydim, xdim))

    # Distance from center
    dx = (x - xdim // 2) / (xdim / 2)
    dy = (y - ydim // 2) / (ydim / 2)

    radius = np.sqrt(dx**2 + dy**2)

    # Frequency bands
    low = radius < 0.2
    medium = (radius >= 0.2) & (radius < 0.5)
    high = radius >= 0.5

    # Frequency directions
    vertical = np.abs(dx) > 2 * np.abs(dy)
    horizontal = np.abs(dy) > 2 * np.abs(dx)

    # Total magnitude (excluding DC component)
    total = np.sum(Fmag) - Fmag[ydim // 2, xdim // 2]

    return np.array([
        np.sum(Fmag[vertical & low]) / total,
        np.sum(Fmag[vertical & medium]) / total,
        np.sum(Fmag[vertical & high]) / total,
        np.sum(Fmag[horizontal & low]) / total,
        np.sum(Fmag[horizontal & medium]) / total,
        np.sum(Fmag[horizontal & high]) / total
    ])


train_dir = "/day_cropped/train"
features = []

for filename in os.listdir(train_dir):
    # Read image in grayscale
    path = os.path.join(train_dir, filename)
    f = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # Apply Hanning window
    ydim, xdim = f.shape
    win = np.outer(np.hanning(ydim), np.hanning(xdim))
    f = f * win

    # Fourier Transform
    F = fft.fftshift(fft.fft2(f))
    Fmag = np.abs(F)

    (
        vertical_low,
        vertical_medium,
        vertical_high,
        horizontal_low,
        horizontal_medium,
        horizontal_high
    ) = get_directional_features(Fmag)

    features.append({
        "filename": filename,
        "fourier_vertical_low": vertical_low,
        "fourier_vertical_medium": vertical_medium,
        "fourier_vertical_high": vertical_high,
        "fourier_horizontal_low": horizontal_low,
        "fourier_horizontal_medium": horizontal_medium,
        "fourier_horizontal_high": horizontal_high
    })


for feature in features[:10]:
    print(feature)