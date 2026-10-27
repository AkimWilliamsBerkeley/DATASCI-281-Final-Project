import os
import cv2
import numpy as np
from numpy import fft
# import pandas as pd


def get_frequency_features(Fmag):
    ydim, xdim = Fmag.shape
    y, x = np.indices((ydim, xdim))

    # Distance from center
    radius = np.sqrt(
        ((y - ydim // 2) / (ydim / 2)) ** 2 +
        ((x - xdim // 2) / (xdim / 2)) ** 2
    )

    # Frequency bands
    low = radius < 0.2
    medium = (radius >= 0.2) & (radius < 0.5)
    high = radius >= 0.5

    total = np.sum(Fmag)

    return np.array([
        np.sum(Fmag[low]) / total,
        np.sum(Fmag[medium]) / total,
        np.sum(Fmag[high]) / total
    ])


train_dir = "cropped/train"
features = []

# calculate features for all train images
for filename in os.listdir(train_dir):
    
    # Read image in grayscale
    path = os.path.join(train_dir, filename)
    f = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if f is None:
        continue
    
    # Apply Hanning window to reduce inaccurate high frequencies caused by the edges of an image
    ydim, xdim = f.shape
    win = np.outer(np.hanning(ydim), np.hanning(xdim))
    f = f * win

    # Fourier Transform
    F = fft.fftshift(fft.fft2(f))
    Fmag = np.abs(F)

    # Extract the 3 features - low frequency, medium frequency, high frequency
    low, medium, high = get_frequency_features(Fmag)

    features.append({
        "filename": filename,
        "fourier_low_frequency": low,
        "fourier_medium_frequency": medium,
        "fourier_high_frequency": high
    })

print(features)