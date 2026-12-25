"""
Camera log formats the worker can read, besides sRGB, linear and ARRI LogC3.

Each one is the maker's published curve (code value 0..1, full range -> linear light) and colour primaries.
All of them use D65 white, like Rec.709, so only a matrix is needed between them.
tests/worker_test.py compares them with values from OpenColorIO's ACES studio config.
"""
import numpy as np

REC709 = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
D65 = (0.3127, 0.3290)


def _to_xyz(primaries):
    """RGB -> XYZ matrix from the xy of red, green and blue, with D65 white."""
    m = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in primaries]).T
    x, y = D65
    return m * np.linalg.solve(m, [x / y, 1.0, (1 - x - y) / y])


def matrix_to_709(primaries):
    return (np.linalg.inv(_to_xyz(REC709)) @ _to_xyz(primaries)).astype(np.float32)


def logc4(v):       # ARRI LogC4
    a, b, c = (2.0 ** 18 - 16) / 117.45, (1023.0 - 95) / 1023, 95.0 / 1023
    s = (7 * float(np.log(2)) * 2 ** (7 - 14 * c / b)) / (a * b)
    t = (2 ** (14 * (-c / b) + 6) - 64) / a
    return np.where(v < 0, v * s + t, (np.power(2.0, 14 * (v - c) / b + 6) - 64) / a)


def slog3(v):       # Sony S-Log3
    cut = 171.2102946929
    return np.where(v >= cut / 1023, np.power(10.0, (v * 1023 - 420) / 261.5) * 0.19 - 0.01,
                    (v * 1023 - 95) * 0.01125 / (cut - 95))


def vlog(v):        # Panasonic V-Log
    b, c, d = 0.00873, 0.241514, 0.598206
    return np.where(v < 0.181, (v - 0.125) / 5.6, np.power(10.0, (v - d) / c) - b)


def log3g10(v):     # RED Log3G10
    a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
    return np.where(v < 0, v / g, (np.power(10.0, v / a) - 1) / b) - c


CAMERAS = {         # name: (curve, matrix to linear Rec.709)
    "logc4": (logc4, matrix_to_709(((0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)))),               # ARRI Wide Gamut 4
    "slog3": (slog3, matrix_to_709(((0.766, 0.275), (0.225, 0.8), (0.089, -0.087)))),                       # S-Gamut3.Cine
    "slog3sg3": (slog3, matrix_to_709(((0.73, 0.28), (0.14, 0.855), (0.1, -0.05)))),                        # S-Gamut3
    "vlog": (vlog, matrix_to_709(((0.73, 0.28), (0.165, 0.84), (0.1, -0.03)))),                             # V-Gamut
    "log3g10": (log3g10, matrix_to_709(((0.780308, 0.304253), (0.121595, 1.493994), (0.095612, -0.084589)))),  # REDWideGamutRGB
}
COLORSPACES = ("srgb", "linear", "logc3") + tuple(CAMERAS)


def camera_to_linear(rgb, name):
    """Camera code values -> linear Rec.709, float32."""
    curve, matrix = CAMERAS[name]
    # code values run from 0 to 1; the limits only stop a plate that is not log at all from overflowing
    return curve(np.clip(rgb, -1, 2)).astype(np.float32) @ matrix.T
