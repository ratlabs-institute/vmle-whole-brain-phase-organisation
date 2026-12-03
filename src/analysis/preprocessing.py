"""
Preprocessing of parcellated timeseries into activity, amplitude, and phase, and the
spectral and amplitude metrics that validate the narrowband phase (Appendix A).
"""


import numpy as np
from scipy import signal


# ============================================================================
# Validation
# ============================================================================
def _validate_timeseries(data: np.ndarray) -> np.ndarray:
    """Return data as a finite timepoints-by-regions float array."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] == 0:
        raise ValueError(
            "Data must be a timepoints-by-regions array with two or more "
            f"timepoints, got shape {data.shape}"
        )
    if not np.isfinite(data).all():
        raise ValueError("Data must be finite.")
    return data


def _validate_band(dt: float, low: float, high: float) -> None:
    """Require 0 <= low < high <= the Nyquist frequency."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Sampling interval must be positive, got {dt}")

    nyquist = 1 / (2 * dt)
    if not 0 <= low < high <= nyquist:
        raise ValueError(
            f"Band [{low}, {high}] Hz must satisfy 0 <= low < high <= "
            f"{nyquist} Hz, the Nyquist frequency."
        )


# ============================================================================
# Pipeline
# ============================================================================
def demean(data: np.ndarray) -> np.ndarray:
    """
    Subtract the temporal mean of each column.

    Rows = timepoints
    Columns = regions

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.

    Returns
    -------
    np.ndarray
        Demeaned timeseries with the same shape as ``data``.
    """
    data = _validate_timeseries(data)
    return data - data.mean(axis=0)


def bandpass(
    data: np.ndarray,
    dt: float,
    low: float,
    high: float,
    order: int,
    passback: bool,
) -> np.ndarray:
    """
    Bandpass filter each column with a zero-phase Butterworth filter.

    Rows = timepoints
    Columns = regions

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.
    dt : float
        Sampling interval in seconds.
    low, high : float
        Passband edges in Hz, with 0 < low < high < the Nyquist frequency.
    order : int
        Butterworth filter order.
    passback : bool
        If True, the filter is applied forward and backward to eliminate phase distortion.
        If False, the filter is applied only forward.

    Returns
    -------
    np.ndarray
        Filtered timeseries with the same shape as ``data``.
    """
    data = _validate_timeseries(data)
    _validate_band(dt, low, high)
    if low == 0 or high == 1 / (2 * dt):
        raise ValueError(
            "Passband edges must lie strictly inside (0, Nyquist)."
        )
    if int(order) != order or order < 1:
        raise ValueError(
            f"Filter order must be a positive integer, got {order}"
        )

    sections = signal.butter(
        int(order),
        [low, high],
        btype="bandpass",
        fs=1 / dt,
        output="sos",
    )
    if passback:
        return signal.sosfiltfilt(sections, data, axis=0)
    else:
        return signal.sosfilt(sections, data, axis=0)


def zscore(data: np.ndarray) -> np.ndarray:
    """
    Scale each column to zero mean and unit variance.

    Rows = timepoints
    Columns = regions

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.

    Returns
    -------
    np.ndarray
        Z-scored timeseries with the same shape as ``data``.
    """
    data = _validate_timeseries(data)
    centred = data - data.mean(axis=0)
    spread = centred.std(axis=0)
    if np.any(spread == 0):
        raise ValueError("Cannot z-score a constant column.")
    return centred / spread


def analytic_signal(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the instantaneous amplitude and phase of each column.

    Rows = timepoints
    Columns = regions

    Parameters
    ----------
    data : np.ndarray
        Narrowband timeseries shaped as timepoints by regions.

    Returns
    -------
    amplitude : np.ndarray
        Instantaneous amplitude envelope, non-negative.
    phase : np.ndarray
        Instantaneous phase in radians, in [-pi, pi].
    """
    data = _validate_timeseries(data)
    analytic = signal.hilbert(data, axis=0)
    return np.abs(analytic), np.angle(analytic)


def central_crop(data: np.ndarray, timepoints: int) -> np.ndarray:
    """Return a centred interval with a fixed number of timepoints.

    For an odd number of discarded samples, the extra sample is removed from the end.
    This makes the rule deterministic while keeping the retained interval as close to the temporal centre as possible.
    """
    data = _validate_timeseries(data)
    if int(timepoints) != timepoints or not 2 <= timepoints <= data.shape[0]:
        raise ValueError(
            "Crop length must be an integer between 2 and the number of "
            f"timepoints ({data.shape[0]}), got {timepoints}"
        )

    start = (data.shape[0] - int(timepoints)) // 2
    return data[start : start + int(timepoints)]


# ============================================================================
# Validation metrics
# ============================================================================
def power_spectrum(
    data: np.ndarray,
    dt: float,
    segment_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the power spectral density of each column.

    Rows = timepoints
    Columns = regions

    The density is estimated with Welch's method, which averages the spectra of overlapping segments and removes each segment's mean.

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.
    dt : float
        Sampling interval in seconds.
    segment_length : int
        Welch segment length in timepoints, at most the number of timepoints.
        Longer segments give finer frequency resolution but noisier estimates.

    Returns
    -------
    frequencies : np.ndarray
        Frequencies in Hz, from 0 to the Nyquist frequency.
    density : np.ndarray
        Power spectral density shaped as frequencies by regions.
    """
    data = _validate_timeseries(data)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Sampling interval must be positive, got {dt}")
    if int(segment_length) != segment_length or not (
        2 <= segment_length <= data.shape[0]
    ):
        raise ValueError(
            "Segment length must be an integer between 2 and the number of "
            f"timepoints ({data.shape[0]}), got {segment_length}"
        )

    return signal.welch(
        data,
        fs=1 / dt,
        nperseg=int(segment_length),
        noverlap=int(segment_length) // 2,
        window="hann",
        detrend="constant",
        scaling="density",
        axis=0,
    )


def power_fraction(
    data: np.ndarray,
    dt: float,
    low: float,
    high: float,
    segment_length: int,
) -> np.ndarray:
    """
    Return the fraction of each column's power between two frequencies.

    Rows = timepoints
    Columns = regions

    The fraction is the area of :func:`power_spectrum` within [low, high] divided by its total area.
    The same function gives three metrics:

    - in-band fraction of the raw signal (gamma): demeaned raw data, the passband edges;
    - narrowband metric (V1): filtered data, the passband edges;
    - Bedrosian metric (V2): the amplitude envelope, from 0 up to the lower passband edge.

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.
    dt : float
        Sampling interval in seconds.
    low, high : float
        Frequency range in Hz, with 0 <= low < high <= the Nyquist frequency.
    segment_length : int
        Welch segment length in timepoints; see :func:`power_spectrum`.

    Returns
    -------
    np.ndarray
        Fraction of power in [low, high] for each column, in [0, 1].
    """
    _validate_band(dt, low, high)
    frequencies, density = power_spectrum(data, dt, segment_length)
    total = density.sum(axis=0)
    if np.any(total == 0):
        raise ValueError(
            "Power fraction is undefined for a column with no power."
        )

    in_range = (frequencies >= low) & (frequencies <= high)
    return density[in_range].sum(axis=0) / total


def low_amplitude_fraction(
    amplitude: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Return the fraction of timepoints with a near-zero amplitude (V3).

    Rows = timepoints
    Columns = regions

    Parameters
    ----------
    amplitude : np.ndarray
        Amplitude envelope shaped as timepoints by regions.
    threshold : float
        Fraction of each column's mean amplitude below which a timepoint counts as near zero, such as 0.01.

    Returns
    -------
    np.ndarray
        Fraction of near-zero timepoints for each column, in [0, 1].
    """
    amplitude = _validate_timeseries(amplitude)
    if np.any(amplitude < 0):
        raise ValueError("Amplitude envelopes must be non-negative.")
    if not 0 < threshold < 1:
        raise ValueError(f"Threshold must lie in (0, 1), got {threshold}")

    return (amplitude < threshold * amplitude.mean(axis=0)).mean(axis=0)
