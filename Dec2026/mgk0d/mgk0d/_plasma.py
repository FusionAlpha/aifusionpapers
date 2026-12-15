"""Coefficients for the common Weideman plasma response."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def coefficients():
    length = np.sqrt(40 / np.sqrt(2))
    t = length * np.tan(np.arange(-79, 80) * np.pi / 160)
    samples = np.r_[0.0, np.exp(-t * t) * (length**2 + t * t)]
    poly = (np.fft.fft(np.fft.fftshift(samples)).real / 160)[1:41][::-1].copy()
    return length, poly
