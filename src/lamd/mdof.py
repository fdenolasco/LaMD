import inspect
import json
import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from numpy.fft import ifft
from scipy.linalg import eigh, expm
from scipy.ndimage import uniform_filter1d
from scipy.signal import lti, lsim
from scipy.sparse import diags


def load_config(config_path: str = "config.json") -> dict:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_file, 'r') as f:
        config = json.load(f)
    return config


def modal_properties(M, C, K):
    """
    Undamped eigenproblem of (K, M).

    Returns
    -------
    frequencies : (n,) natural frequencies [Hz]
    Phi         : (n, n) mass-normalized mode shapes (columns), sign-conditioned so
                  the largest component of each mode is positive
    zeta        : (n,) modal damping ratios
    """
    eigvals, Phi = eigh(K, M)          # eigh(K, M) already returns M-orthonormal modes

    # Sign conditioning
    idx = np.argmax(np.abs(Phi), axis=0)
    signs = np.sign(Phi[idx, np.arange(Phi.shape[1])])
    Phi = Phi * signs

    # Explicit mass normalization (guards against round-off)
    Phi = Phi / np.sqrt(np.einsum('ij,ik,kj->j', Phi, M, Phi))

    omega = np.sqrt(np.real(eigvals))
    frequencies = omega / (2 * np.pi)

    zeta = np.einsum('ij,ik,kj->j', Phi, C, Phi) / (2 * omega * np.einsum('ij,ik,kj->j', Phi, M, Phi))
    return frequencies, Phi, zeta


class MDOFAnalysis:
    def __init__(self, M, C, K, excitation_type='white', exc_position=None, duration=10.0, dt=0.01,
                 amplitude=1, frequency=1, f1=0, f2=None, x0=None, v0=None):

        self.M = M
        self.C = C
        self.K = K
        self.n = M.shape[0]
        self.f1 = f1
        self.f2 = f2

        self.x0 = np.zeros(self.n) if x0 is None else x0
        self.v0 = np.zeros(self.n) if v0 is None else v0

        self.duration = duration
        self.dt = dt
        self.amplitude = amplitude
        if exc_position is not None:
            self.position = exc_position-1
        else:
            pos = range(self.n)
            self.position = random.choice(pos)
        self.frequency = frequency
        self.excitation_type = excitation_type

        self.eigen_problem()
        self.generate_excitation()
        self.simulate_response()

    def eigen_problem(self):
        self.frequencies, self.eigvecs_mass_norm, self.modal_damping = modal_properties(self.M, self.C, self.K)
        # Kept for backwards compatibility: eigvecs used to be mass-normalized in place
        self.eigvecs = self.eigvecs_mass_norm
        return self.frequencies, self.eigvecs, self.modal_damping, self.eigvecs_mass_norm

    def white_noise_excitation(self):
        t = np.arange(0, self.duration, self.dt)
        n_steps = len(t)
        F = np.zeros((self.n, n_steps))
        F[self.position, :] = np.random.normal(0, self.amplitude, n_steps)
        return F, t

    def sine_excitation(self):
        t = np.arange(0, self.duration, self.dt)
        n_steps = len(t)
        F = np.zeros((self.n, n_steps))
        F[self.position, :] = np.sin(2 * np.pi * self.frequency * t) * self.amplitude
        return F, t

    def multisine_dt(self,
                    R: int = 1,
                    P: int = 1,
                    lines='full',
                    rms: float = 1,
                    ngroup: int = 4):
        """
        Multisine excitation using duration and timestep instead of N and fs
        """

        fs = 1 / self.dt
        N_total = int(np.round(self.duration / self.dt))
        f1 = self.f1
        f2 = self.f2

        # Ensure periodicity: samples per period
        if N_total % P != 0:
            raise ValueError("duration/dt must be divisible by P (integer number of periods)")

        N = N_total // P  # samples per period

        if f2 is None:
            f2 = np.floor(0.9 * fs / 2)

        if fs < 2 * f2:
            raise AssertionError(f"fs should be >= 2*f2 (fs={fs}, f2={f2})")

        # frequency resolution
        f0 = fs / N

        VALID_LINES = {'full', 'odd', 'oddrandom'}

        if isinstance(lines, str) and lines.lower() in VALID_LINES:
            lines = lines.lower()

            lines_min = int(np.ceil(f1 / f0))
            lines_max = int(np.floor(f2 / f0))
            _lines = np.arange(lines_min, lines_max, dtype=int)

        elif isinstance(lines, (np.ndarray, list)):
            _lines = np.array(lines)

        else:
            raise ValueError("Invalid lines argument")

        # remove DC
        if len(_lines) > 0 and _lines[0] == 0:
            _lines = _lines[1:]

        # line selection
        if isinstance(lines, str):
            if lines == 'odd':
                _lines = _lines[_lines % 2 == 1]

            elif lines == 'oddrandom':
                _lines = _lines[_lines % 2 == 1]
                nlines = len(_lines)
                nremove = int(np.floor(nlines / ngroup))
                idx = np.random.randint(ngroup, size=nremove) + ngroup * np.arange(nremove)
                _lines = np.delete(_lines, idx)

        nlines = len(_lines)

        # frequency domain signal
        U = np.zeros((R, N), dtype=complex)
        U[:, _lines] = np.exp(2j * np.pi * np.random.rand(R, nlines))

        # time domain
        u = 2 * np.real(ifft(U, axis=1))
        u = rms * u / np.std(u[0])

        # repeat periods
        u = np.tile(u, (1, P))

        t = np.arange(0, self.duration, self.dt)
        n_steps = len(t)
        F = np.zeros((self.n, n_steps))
        F[self.position, :] = u[0]

        return F, t

    def generate_excitation(self):
        if self.excitation_type == 'white':
            self.F, self.t = self.white_noise_excitation()
        elif self.excitation_type == 'sine':
            self.F, self.t = self.sine_excitation()
        elif self.excitation_type == 'multisine':
            self.F, self.t = self.multisine_dt()
        return self.F, self.t

    def simulate_response(self):
        Minv = np.linalg.inv(self.M)

        A = np.block([
            [np.zeros((self.n, self.n)), np.eye(self.n)],
            [-Minv @ self.K,            -Minv @ self.C]
        ])

        B = np.block([
            [np.zeros((self.n, self.n))],
            [Minv]
        ])

        C_out = np.block([
            [np.eye(self.n),             np.zeros((self.n, self.n))],
            [np.zeros((self.n, self.n)), np.eye(self.n)],
            [-Minv @ self.K,            -Minv @ self.C],
        ])

        D_out = np.block([
            [np.zeros((self.n, self.n))],
            [np.zeros((self.n, self.n))],
            [Minv],
        ])

        sys = lti(A, B, C_out, D_out)
        U = self.F.T
        x0_state = np.concatenate([self.x0, self.v0])

        t_out, Y, _ = lsim(sys, U=U, T=self.t, X0=x0_state)

        self.disp = Y[:, :self.n]
        self.vel  = Y[:, self.n:2 * self.n]
        self.acc  = Y[:, 2 * self.n:3 * self.n]

        return t_out, self.disp, self.vel, self.acc


class MDOFSimulator:
    """
    Fast simulator for MANY realizations of the same structure (same M, C, K).

    Structural properties and the exact zero-order-hold discretization are computed
    once; all realizations are then stepped together, so the per-step Python overhead
    is paid once for a whole batch of systems instead of once per system.
    """

    def __init__(self, M, C, K, dt=0.01):
        self.M = M
        self.C = C
        self.K = K
        self.n = M.shape[0]
        self.dt = dt

        self.frequencies, self.eigvecs_mass_norm, self.modal_damping = modal_properties(M, C, K)

        n = self.n
        Minv = np.linalg.inv(M)
        A = np.block([
            [np.zeros((n, n)), np.eye(n)],
            [-Minv @ K,        -Minv @ C]
        ])
        B = np.vstack([np.zeros((n, n)), Minv])

        # Exact ZOH discretization (accurate for any dt as long as the input is piecewise constant)
        E = expm(np.block([[A, B], [np.zeros((n, 3 * n))]]) * dt)
        self.Ad = E[:2 * n, :2 * n]
        self.Bd = E[:2 * n, 2 * n:]

    def n_steps(self, duration):
        return int(round(duration / self.dt))

    def multisine(self, n_steps, rms, rng, f1=0.0, f2=None):
        """
        Random-phase multisine for a batch of systems, shape (n_steps, batch).

        All frequency lines k*fs/n_steps in [f1, f2] (DC excluded) get unit amplitude and a
        random phase; the record is exactly one period, so the excited lines fall on FFT bins.
        Each signal is scaled to the requested RMS.
        """
        rms = np.asarray(rms, dtype=float)
        fs = 1 / self.dt
        f2 = np.floor(0.9 * fs / 2) if f2 is None else f2
        if f2 > fs / 2:
            raise ValueError(f"f2 = {f2} Hz is above the Nyquist frequency {fs / 2} Hz")
        f0 = fs / n_steps
        lines = np.arange(int(np.ceil(f1 / f0)), int(np.floor(f2 / f0)) + 1)
        lines = lines[(lines > 0) & (lines <= n_steps // 2)]

        U = np.zeros((rms.size, n_steps // 2 + 1), dtype=complex)
        U[:, lines] = np.exp(2j * np.pi * rng.random((rms.size, lines.size)))
        u = np.fft.irfft(U, n=n_steps, axis=1)
        u /= u.std(axis=1, keepdims=True)
        return (u * rms[:, None]).T

    def excitation(self, excitation_type, n_steps, amplitudes, frequencies, rng, f1=0.0, f2=None):
        """Force time series for a batch of systems, shape (n_steps, batch)."""
        amplitudes = np.asarray(amplitudes, dtype=float)
        if excitation_type == 'white':
            return rng.standard_normal((n_steps, amplitudes.size)) * amplitudes
        if excitation_type == 'sine':
            t = np.arange(n_steps) * self.dt
            return np.sin(2 * np.pi * np.outer(t, frequencies)) * amplitudes
        if excitation_type == 'multisine':
            # amplitude = RMS of the multisine; band [f1, f2]
            return self.multisine(n_steps, amplitudes, rng, f1=f1, f2=f2)
        raise ValueError(f"Unsupported excitation_type for MDOFSimulator: {excitation_type}")

    def simulate(self, u, positions):
        """
        Step a batch of systems from rest.

        u         : (n_steps, batch) force applied at one DOF per system
        positions : (batch,) 0-based index of the excited DOF of each system
        returns   : displacements, shape (batch, n_dofs, n_steps), float64
        """
        n_steps, batch = u.shape
        n = self.n
        AdT = np.ascontiguousarray(self.Ad.T)
        b = self.Bd[:, positions].T                      # (batch, 2n) input column per system

        disp = np.empty((n_steps, batch, n))
        disp[0] = 0.0
        z = np.zeros((batch, 2 * n))
        z_next = np.empty_like(z)
        for k in range(n_steps - 1):
            np.matmul(z, AdT, out=z_next)
            z_next += u[k, :, None] * b
            z, z_next = z_next, z
            disp[k + 1] = z[:, :n]
        return disp.transpose(1, 2, 0)

    def simulate_dataset(self, config, n_systems, seed=0, amp_range=(0.5, 2.0), freq_range=(0.5, 2.0),
                         f_max=None, chunk_size=256, dtype=np.float32, progress=True, return_force=False):
        """
        Simulate n_systems realizations with randomized excitation amplitude/frequency.

        f_max=None -> returns (disp, t):     disp of shape (n_systems, n_dofs, n_steps), real `dtype`
        f_max=x    -> returns (spectra, f):  rfft of disp truncated to f <= f_max,
                                             shape (n_systems, n_dofs, n_freq), complex64
        Only one chunk of full time histories is ever held in memory.

        return_force=True -> also returns a dict {"force": ..., "position": ...} with the force applied
        to each system (spectrum truncated to f <= f_max, or the time series if f_max is None) and the
        0-based excited DOF. The simulated data are identical with or without it.
        """
        rng = np.random.default_rng(seed)
        n = self.n
        n_steps = self.n_steps(config['duration'])

        amps = config['amplitude'] * rng.uniform(*amp_range, n_systems)
        freqs_exc = config['frequency'] * rng.uniform(*freq_range, n_systems)
        if config.get('exc_position') is not None:
            positions = np.full(n_systems, config['exc_position'] - 1)
        else:
            positions = rng.choice(range(n), size=n_systems)

        if f_max is not None:
            f_full = np.fft.rfftfreq(n_steps, d=self.dt)
            keep = f_full <= f_max
            axis = f_full[keep]
            out = np.empty((n_systems, n, keep.sum()), dtype=np.complex64)
            forces = np.empty((n_systems, keep.sum()), dtype=np.complex64) if return_force else None
        else:
            axis = np.arange(n_steps) * self.dt
            out = np.empty((n_systems, n, n_steps), dtype=dtype)
            forces = np.empty((n_systems, n_steps), dtype=dtype) if return_force else None

        starts = range(0, n_systems, chunk_size)
        if progress:
            from tqdm.auto import tqdm
            starts = tqdm(starts, desc="simulating", unit="chunk")

        for s in starts:
            sl = slice(s, min(s + chunk_size, n_systems))
            u = self.excitation(config['excitation_type'], n_steps, amps[sl], freqs_exc[sl], rng,
                                f1=config.get('f1', 0.0), f2=config.get('f2'))
            disp = self.simulate(u, positions[sl])
            if f_max is not None:
                out[sl] = np.fft.rfft(disp, axis=-1)[..., keep]
                if return_force:
                    forces[sl] = np.fft.rfft(u, axis=0)[keep].T
            else:
                out[sl] = disp
                if return_force:
                    forces[sl] = u.T
        if return_force:
            return out, axis, {"force": forces, "position": positions}
        return out, axis


class SystemGenerator:
    def __init__(
        self,
        ndof: int,
        mass: float,
        stiffness: float,
        damping: float,
        distance: float
    ):
        self.n = ndof
        self.mass = mass
        self.stiffness = stiffness
        self.zeta = damping
        self.distance = distance

        self.generate_matrices()

    @classmethod
    def from_config(cls, config: dict) -> "SystemGenerator":
        """Build from a config dict, ignoring keys the constructor does not take."""
        params = [p for p in inspect.signature(cls.__init__).parameters if p != 'self']
        return cls(**{k: config[k] for k in params if k in config})

    def generate_matrices(self):

        # --- Mass matrix
        masses = np.full(self.n, self.mass)
        self.M = diags(masses).toarray()

        # --- Stiffness matrix (chain structure)
        k = np.full(self.n, self.stiffness)

        k_main_diag = k + np.pad(k[1:], (0, 1))
        k_codiags = -k[1:]

        self.K = diags(
            diagonals=[k_codiags, k_main_diag, k_codiags],
            offsets=[-1, 0, 1]
        ).toarray()

        # --- Distances between DOFs
        self.distances = np.full(self.n - 1, self.distance)

        # --- Natural frequencies (symmetric generalized eigenproblem)
        omega = np.sqrt(eigh(self.K, self.M, eigvals_only=True))

        omega1 = omega[0]
        omega2 = omega[1] if self.n > 1 else omega[0]

        # --- Rayleigh damping
        alpha = self.zeta * 2 * omega1 * omega2 / (omega1 + omega2)
        beta = self.zeta * 2 / (omega1 + omega2)

        self.C = alpha * self.M + beta * self.K

        return self.M, self.C, self.K, self.distances


# ---------------------------------------------------------------------------
# Post-processing helpers (vectorized over systems)
# ---------------------------------------------------------------------------

def modal_expansion(X, Phi_r, sensor_dofs: Sequence[int]):
    """
    Classical modal expansion (MDE).

    X           : (..., n_dofs, n_samples) time or frequency data (real or complex)
    Phi_r       : (n_dofs, n_modes) retained mode shapes
    returns     : X_hat (..., n_dofs, n_samples), q (..., n_modes, n_samples)
    """
    Phi_r = np.asarray(Phi_r, dtype=np.real(X).dtype)
    Phi_s_pinv = np.linalg.pinv(Phi_r[sensor_dofs])
    q = Phi_s_pinv @ X[..., sensor_dofs, :]
    return Phi_r @ q, q


def nmae_table(x_true, x_pred, eps=1e-12):
    """
    Normalized MAE [%] per system and DOF, normalized by each signal's range.

    x_true, x_pred : (n_systems, n_dofs, n_samples) real arrays
    returns        : DataFrame (n_systems x n_dofs)
    """
    mae = np.mean(np.abs(x_true - x_pred), axis=-1)
    signal_range = x_true.max(axis=-1) - x_true.min(axis=-1)
    nmae = np.round(mae / (signal_range + eps) * 100, 2)
    return pd.DataFrame(
        nmae,
        index=[f"system_{i}" for i in range(nmae.shape[0])],
        columns=[f"error_node_{d}" for d in range(nmae.shape[1])],
    )


def one_sided_psd(X, fs, n_samples, kernel_size=3, window_norm=1.0):
    """
    One-sided PSD from an rfft spectrum (last axis), smoothed with a moving average.
    n_samples must be the ORIGINAL number of time samples (not the truncated length).
    """
    S = 2 * np.abs(X) ** 2 / (fs * n_samples * window_norm)
    if kernel_size > 1:
        S = uniform_filter1d(S, size=kernel_size, axis=-1, mode='constant')
    return S
