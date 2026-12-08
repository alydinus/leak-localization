"""Two-hydrophone pipe-acoustics simulator with known leak positions.

Model (1-D, fluid-dominated wave, linear):
  * the leak is a point source of broadband noise at x_L on a straight pipe line;
  * every propagation path of length L is a delay L/c with frequency-dependent
    attenuation exp(-beta * omega * L / c) (Gao et al. 2004; beta from the wall loss
    factor and the share of the wave's stiffness the wall supplies);
  * joints, tees and the pipe ends beyond the sensors are point reflectors with
    pressure reflection coefficient R and transmission T = 1 + R (a tee between equal
    pipes gives R = -1/3); first-order reflections are rendered with the image method;
  * independent sensor noise (white, pink or a recorded background noise) is added at
    a controlled in-band SNR; channel 2 can carry a gain mismatch and a clock offset.

Labels follow leakloc.physics: tau = t2 - t1 = (D - 2 x_L) / c.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import fft as sfft

from ..config import resolve
from ..data.dataset import background_noise_paths, load_raw
from ..data.preprocess import band_power
from ..physics import MATERIALS, WATER_BULK_MODULUS, fluid_wave_speed, position_to_tdoa

MATERIAL_WEIGHTS = {"pvc": 0.35, "pe": 0.2, "cast_iron": 0.2, "ductile_iron": 0.15, "steel": 0.1}
REFLECTION_REF_HZ = 300.0  # frequency at which reflection strength is summarized
REFLECTION_HEAVY = 0.4  # strongest reflection / direct amplitude above this -> "heavy"
SPLIT_OFFSET = {"train": 0, "val": 1_000_000, "test": 2_000_000}


def sample_seed(base_seed: int, split: str, i: int) -> int:
    return base_seed * 10_000_000 + SPLIT_OFFSET[split] + i


def noise_banks(cfg: dict) -> dict[str, NoiseBank]:
    """Background noise split in time: the head goes to train/val, the tail to test."""
    if "real" not in cfg["synthetic"]["noise_kinds"]:
        return {split: None for split in SPLIT_OFFSET}
    frac = cfg["synthetic"]["noise_train_fraction"]
    recs = [load_raw(p) for p in background_noise_paths(resolve(cfg["real"]["root"]))]
    if not recs:
        raise FileNotFoundError("Real background noise is missing. Download Hydrophone data or use configs/submission.yaml.")
    head = NoiseBank([r[: int(len(r) * frac)] for r in recs])
    tail = NoiseBank([r[int(len(r) * frac) :] for r in recs])
    return {"train": head, "val": head, "test": tail}


@dataclass
class Scenario:
    spacing: float  # D, m
    x_leak: float  # m from sensor 1
    material: str
    c: float  # true wave speed, m/s
    c_nominal: float  # textbook speed for the material, m/s
    beta: float  # attenuation coefficient
    reflectors: list[tuple[float, float]] = field(default_factory=list)  # (x, R)
    snr_db: float = 10.0
    noise_kind: str = "white"
    src_band: tuple[float, float] = (80.0, 2500.0)
    src_tilt: float = 0.5  # source PSD ~ f^-tilt
    gain_mismatch_db: float = 0.0
    clock_offset_s: float = 0.0

    @property
    def tdoa(self) -> float:
        return float(position_to_tdoa(self.x_leak, self.spacing, self.c))

    def to_row(self) -> dict:
        d = asdict(self)
        d["reflectors"] = ";".join(f"{x:.3f}:{r:.3f}" for x, r in self.reflectors)
        d["src_band"] = f"{self.src_band[0]:.1f}-{self.src_band[1]:.1f}"
        d["n_reflectors"] = len(self.reflectors)
        d["tdoa"] = self.tdoa
        return d


def _beta(E: float, a: float, h: float, loss_factor: float) -> float:
    """Attenuation coefficient: half the loss factor times the wall's stiffness share."""
    ratio = 2.0 * WATER_BULK_MODULUS * a / (E * h)
    return 0.5 * loss_factor * ratio / (1.0 + ratio)


def sample_scenario(
    rng: np.random.Generator,
    spacing_range=(10.0, 60.0),
    snr_range=(-10.0, 20.0),
    noise_kinds=("white", "pink", "real"),
    material: str | None = None,
    max_joints: int = 4,
) -> Scenario:
    if material is None:
        names = list(MATERIAL_WEIGHTS)
        material = names[rng.choice(len(names), p=np.array(list(MATERIAL_WEIGHTS.values())))]
    m = MATERIALS[material]
    # Real pipes deviate from datasheet values; c_true scatters around c_nominal.
    E = m.youngs_modulus * rng.uniform(0.85, 1.15)
    h = m.wall_thickness * rng.uniform(0.9, 1.1)
    eta = m.loss_factor * rng.uniform(0.7, 1.3)
    c = fluid_wave_speed(E, m.inner_radius, h)

    D = rng.uniform(*spacing_range)
    x_leak = rng.uniform(0.05 * D, 0.95 * D)

    reflectors = []
    for side in (-1, 1):  # pipe ends / large junctions beyond each sensor
        ext = rng.uniform(2.0, 30.0)
        x = -ext if side < 0 else D + ext
        reflectors.append((x, rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)))
    for _ in range(rng.integers(0, max_joints + 1)):  # joints and tees
        x = rng.uniform(reflectors[0][0], reflectors[1][0])
        R = -1.0 / 3.0 if rng.random() < 0.3 else rng.choice([-1, 1]) * rng.uniform(0.05, 0.3)
        reflectors.append((x, R))

    return Scenario(
        spacing=D,
        x_leak=x_leak,
        material=material,
        c=float(c),
        c_nominal=float(m.wave_speed),
        beta=float(_beta(E, m.inner_radius, h, eta)),
        reflectors=reflectors,
        snr_db=float(rng.uniform(*snr_range)),
        noise_kind=str(rng.choice(list(noise_kinds))),
        src_band=(float(rng.uniform(50, 150)), float(rng.uniform(1500, 3500))),
        src_tilt=float(rng.uniform(0.0, 1.0)),
        gain_mismatch_db=float(rng.uniform(-3.0, 3.0)),
        clock_offset_s=float(rng.uniform(-10e-6, 10e-6)),
    )


def propagation_paths(sc: Scenario) -> list[list[tuple[float, float]]]:
    """For each sensor, the (path length, amplitude factor) of every arrival:
    the direct wave (with transmission losses through crossed reflectors) plus one
    first-order reflection per reflector lying on the far side of the leak or sensor."""
    sensors = (0.0, sc.spacing)
    xl = sc.x_leak

    def crossing_gain(a: float, b: float, skip=None) -> float:
        lo, hi = min(a, b), max(a, b)
        g = 1.0
        for i, (x, R) in enumerate(sc.reflectors):
            if i != skip and lo < x < hi:
                g *= 1.0 + R
        return g

    out = []
    for xs in sensors:
        paths = [(abs(xl - xs), crossing_gain(xl, xs))]
        lo, hi = min(xl, xs), max(xl, xs)
        for i, (x, R) in enumerate(sc.reflectors):
            if lo < x < hi:
                continue  # between leak and sensor: transmits, cannot reflect back to xs
            g = R * crossing_gain(xl, x, skip=i) * crossing_gain(x, xs, skip=i)
            paths.append((abs(xl - x) + abs(x - xs), g))
        out.append(paths)
    return out


def reflection_ratio(sc: Scenario, ref_hz: float = REFLECTION_REF_HZ) -> float:
    """Strongest reflected arrival relative to the direct one, at ref_hz, worst sensor."""
    w = 2 * np.pi * ref_hz
    worst = 0.0
    for paths in propagation_paths(sc):
        amp = [abs(g) * np.exp(-sc.beta * w * L / sc.c) for L, g in paths]
        if amp[0] > 0 and len(amp) > 1:
            worst = max(worst, max(amp[1:]) / amp[0])
    return float(worst)


class NoiseBank:
    """Segments of recorded background noise, drawn at random offsets."""

    def __init__(self, recordings: list[np.ndarray]):
        self.recordings = [r.astype(np.float64) for r in recordings if len(r) > 0]

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        r = self.recordings[rng.integers(len(self.recordings))]
        if len(r) <= n:
            return np.resize(r, n)
        start = rng.integers(0, len(r) - n)
        return r[start : start + n]


def _colored_noise(rng, n, kind, noise_bank, fs):
    if kind == "real":
        if noise_bank is None or not noise_bank.recordings:
            raise ValueError("Real noise requested without a nonempty NoiseBank")
        return noise_bank.sample(rng, n)
    if kind not in ("white", "pink"):
        raise ValueError(f"Unknown noise kind: {kind}")
    w = rng.standard_normal(n)
    if kind == "pink":
        W = np.fft.rfft(w)
        f = np.fft.rfftfreq(n, 1 / fs)
        W[1:] /= np.sqrt(f[1:])
        W[0] = 0
        w = np.fft.irfft(W, n)
    return w


class PipeSimulator:
    def __init__(self, fs: int = 8000, n_samples: int = 4096, band=(100.0, 2000.0), noise_bank=None):
        self.fs = fs
        self.n = n_samples
        self.band = band
        self.noise_bank = noise_bank

    def clean(self, sc: Scenario, rng: np.random.Generator) -> np.ndarray:
        """Noise-free received signals (2, n)."""
        paths = propagation_paths(sc)
        longest = max(L for p in paths for L, _ in p)
        pad = int(np.ceil(longest / sc.c * self.fs)) + 256
        L = sfft.next_fast_len(self.n + pad)
        f = np.fft.rfftfreq(L, 1 / self.fs)
        w = 2 * np.pi * f

        S = np.fft.rfft(rng.standard_normal(L))
        shape = np.zeros_like(f)
        lo, hi = sc.src_band
        nz = f > 0
        shape[nz] = f[nz] ** (-sc.src_tilt / 2) / np.sqrt(
            (1 + (lo / f[nz]) ** 4) * (1 + (f[nz] / hi) ** 4)
        )
        S *= shape

        out = np.empty((2, self.n))
        for ch, ch_paths in enumerate(paths):
            H = np.zeros_like(S)
            for length, g in ch_paths:
                t = length / sc.c
                H += g * np.exp(-sc.beta * w * t) * np.exp(-1j * w * t)
            if ch == 1:
                H *= 10 ** (sc.gain_mismatch_db / 20) * np.exp(-1j * w * sc.clock_offset_s)
            out[ch] = np.fft.irfft(S * H, L)[: self.n]
        return out

    def render(self, sc: Scenario, seed: int) -> np.ndarray:
        """Received pair (2, n) at the scenario's in-band SNR, scaled to unit RMS on ch 1.

        The same seed with a different snr_db gives the same source and noise
        waveforms, so SNR sweeps change only the mixing ratio.
        """
        rng = np.random.default_rng(seed)
        x = self.clean(sc, rng)
        noise = np.stack([_colored_noise(rng, self.n, sc.noise_kind, self.noise_bank, self.fs) for _ in range(2)])
        ps = band_power(x, self.fs, self.band)
        pn = band_power(noise, self.fs, self.band)
        noise *= np.sqrt(ps / (pn * 10 ** (sc.snr_db / 10)))[:, None]
        y = x + noise
        return (y / (y[0].std() + 1e-12)).astype(np.float32)
