"""Channel abstractions, grid specifications, and runtime channel implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from simulator_awgn_python.channel import AwgnQAMChannel, Modulation

_AWGN_CHANNEL_OUTPUTS = ("soft", "hard", "received")
_BEC_CHANNEL_OUTPUTS = ("erasure", "hard")


@dataclass(frozen=True)
class ChannelGridSpec:
    """Grid, ordering, validation, and formatting rules for a channel parameter."""

    param_name: str
    range_keys: tuple[str, ...]
    precision_keys: tuple[str, ...]
    axis_label: str
    in_ber_label: str
    higher_is_cleaner: bool
    default_precision: int = 6
    valid_bounds: tuple[float, float] | None = None

    def sort_for_scheduler(self, values: np.ndarray) -> np.ndarray:
        """Order grid values from highest error probability to lowest error probability."""
        arr = np.atleast_1d(np.asarray(values, dtype=float))
        sorted_values = np.sort(arr)
        if self.higher_is_cleaner:
            return sorted_values
        return sorted_values[::-1].copy()

    def validate_values(self, values: np.ndarray) -> None:
        """Validate finiteness and optional closed interval bounds for grid values."""
        arr = np.asarray(values)
        if arr.size == 0:
            raise ValueError(f"{self.param_name} range must not be empty")
        if arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{self.param_name} values must be numeric")
        arr_float = arr.astype(float, copy=False)
        if not np.all(np.isfinite(arr_float)):
            raise ValueError(f"{self.param_name} values must be finite")
        if self.valid_bounds is not None:
            low, high = self.valid_bounds
            if np.any((arr_float < low) | (arr_float > high)):
                raise ValueError(
                    f"{self.param_name} values must lie within [{low}, {high}]"
                )

    def format_point(self, value: float, precision: int | None = None) -> str:
        """Format a channel parameter value as a human-readable log label."""
        p = self.default_precision if precision is None else int(precision)
        if p < 0:
            raise ValueError(f"Precision must be non-negative, got {p}")
        val = float(value)
        if val == 0.0:
            val = 0.0
        if self.param_name == "snr":
            return f"SNR {val:+2.{p}f} dB"
        return f"{self.param_name} {val:.{p}f}"


AWGN_GRID_SPEC = ChannelGridSpec(
    param_name="snr",
    range_keys=("snr_range", "param_range"),
    precision_keys=("snr_precision", "param_precision"),
    axis_label="Signal to noise ratio, [dB]",
    in_ber_label="Uncoded BER",
    higher_is_cleaner=True,
    default_precision=6,
    valid_bounds=None,
)

BSC_GRID_SPEC = ChannelGridSpec(
    param_name="tau",
    range_keys=("tau_range", "tau", "param_range"),
    precision_keys=("tau_precision", "param_precision"),
    axis_label="BSC crossover probability, tau",
    in_ber_label="Uncoded BER",
    higher_is_cleaner=False,
    default_precision=6,
    valid_bounds=(0.0, 0.5),
)

BEC_GRID_SPEC = ChannelGridSpec(
    param_name="epsilon",
    range_keys=("epsilon_range", "epsilon", "param_range"),
    precision_keys=("epsilon_precision", "param_precision"),
    axis_label="BEC erasure probability, epsilon",
    in_ber_label="Channel erasure rate",
    higher_is_cleaner=False,
    default_precision=6,
    valid_bounds=(0.0, 1.0),
)


@runtime_checkable
class Channel(Protocol):
    """Runtime channel writing observations into a preallocated LLR buffer."""

    def run(self, param: float, rng: np.random.Generator) -> tuple[float, float]:
        """Simulate one channel transmission and return ``(in_ber, in_ser)``."""
        ...


@runtime_checkable
class ChannelDescriptor(Protocol):
    """Static metadata and factory interface for a channel configuration."""

    name: str
    grid_spec: ChannelGridSpec

    def filename_suffix(self) -> str:
        """Return suffix appended to simulation result filenames."""
        ...

    def title_suffix(self) -> str:
        """Return suffix appended to live-plot titles."""
        ...

    def summary_lines(self) -> list[str]:
        """Return human-readable summary lines describing channel parameters."""
        ...

    def theoretical_in_ber(self, grid: np.ndarray) -> np.ndarray:
        """Return theoretical input BER or erasure rate across ``grid``."""
        ...

    def instantiate(
        self,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> Channel:
        """Create a runtime channel bound to preallocated bit and LLR arrays."""
        ...


def _validate_channel_buffers(tx_bits: np.ndarray, llr_in: np.ndarray) -> None:
    if not isinstance(tx_bits, np.ndarray) or not isinstance(llr_in, np.ndarray):
        raise ValueError("Channel operates with np.ndarray buffers")
    if tx_bits.ndim != 1 or llr_in.ndim != 1:
        raise ValueError("Channel operates with one-dimensional arrays only")
    if tx_bits.shape != llr_in.shape:
        raise ValueError(
            f"tx_bits shape {tx_bits.shape} does not match llr_in shape {llr_in.shape}"
        )
    if tx_bits.dtype.kind not in ("u", "i", "b"):
        raise ValueError(f"Unsupported tx_bits dtype: {tx_bits.dtype}")
    if llr_in.dtype not in (np.float32, np.float64):
        raise ValueError(
            f"Unsupported llr_in dtype {llr_in.dtype}; expected float32 or float64"
        )


def _validate_probability(param: float, upper_bound: float, label: str) -> float:
    prob = float(param)
    if not np.isfinite(prob) or not (0.0 <= prob <= upper_bound):
        raise ValueError(f"{label} must be in [0.0, {upper_bound}], got {param!r}")
    return prob


class _MemorylessChannelBase:
    """Shared buffer setup for discrete memoryless binary channels."""

    def __init__(
        self,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> None:
        _validate_channel_buffers(tx_bits, llr_in)
        self._tx_bits = tx_bits
        self._llr = llr_in
        self._is_azcw = bool(is_azcw)


class AwgnChannel:
    """Runtime AWGN channel wrapping ``AwgnQAMChannel`` and output scaling."""

    def __init__(
        self,
        modulation: str,
        channel_output: str,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> None:
        if channel_output not in _AWGN_CHANNEL_OUTPUTS:
            raise ValueError(f"Channel output {channel_output!r} is not supported")
        self._channel = AwgnQAMChannel(modulation, tx_bits, llr_in, is_azcw)
        self.modulation = self._channel.modulation
        self._channel_output = channel_output
        self._llr = llr_in

    def run(self, param: float, rng: np.random.Generator) -> tuple[float, float]:
        """Run AWGN modulation/demodulation at SNR ``param`` [dB]."""
        in_ber, in_ser = self._channel.run(param, rng)
        if self._channel_output == "hard":
            self._llr[:] = np.sign(self._llr)
        elif self._channel_output == "received":
            sigma_noise = self.modulation.sigma_noise(param)
            self._llr[:] *= sigma_noise ** 2 / 2
        return float(in_ber), float(in_ser)


@dataclass(frozen=True)
class AwgnChannelDescriptor:
    """Descriptor for AWGN channels with BPSK/QPSK/PAM-4/QAM-16 modulation."""

    modulation: str
    channel_output: str = "soft"
    name: str = field(default="awgn", init=False, repr=False)
    grid_spec: ChannelGridSpec = field(default=AWGN_GRID_SPEC, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.modulation, str) or not self.modulation:
            raise ValueError("AWGN modulation must be a non-empty string")
        Modulation(self.modulation)
        if self.channel_output not in _AWGN_CHANNEL_OUTPUTS:
            raise ValueError(f"Channel output {self.channel_output!r} is not supported")

    def filename_suffix(self) -> str:
        return f"{self.modulation}_{self.channel_output}"

    def title_suffix(self) -> str:
        return f"modulation {self.modulation}-{self.channel_output}"

    def summary_lines(self) -> list[str]:
        return [
            f"  Modulation:                        {self.modulation.upper()}",
            f"  Channel output:                    {self.channel_output}",
        ]

    def theoretical_in_ber(self, grid: np.ndarray) -> np.ndarray:
        return np.asarray(
            Modulation(self.modulation).get_ber(np.asarray(grid, dtype=float)),
            dtype=float,
        )

    def instantiate(
        self,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> AwgnChannel:
        return AwgnChannel(
            modulation=self.modulation,
            channel_output=self.channel_output,
            tx_bits=tx_bits,
            llr_in=llr_in,
            is_azcw=is_azcw,
        )


class BscChannel(_MemorylessChannelBase):
    """Runtime Binary Symmetric Channel writing signed hard decisions (+1 / -1)."""

    def run(self, param: float, rng: np.random.Generator) -> tuple[float, float]:
        """Flip bits independently with probability ``param`` (tau)."""
        tau = _validate_probability(param, 0.5, "BSC crossover probability")
        if self._tx_bits.size == 0:
            return 0.0, 0.0
        flips = rng.random(self._tx_bits.shape) < tau
        rx_bits = flips if self._is_azcw else ((self._tx_bits != 0) ^ flips)
        self._llr[:] = 1.0 - 2.0 * rx_bits
        rate = float(np.mean(flips))
        return rate, rate


@dataclass(frozen=True)
class BscChannelDescriptor:
    """Descriptor for the Binary Symmetric Channel (BSC)."""

    channel_output: str = "hard"
    name: str = field(default="bsc", init=False, repr=False)
    grid_spec: ChannelGridSpec = field(default=BSC_GRID_SPEC, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.channel_output != "hard":
            raise ValueError(
                f"BSC only supports 'hard' channel output, got {self.channel_output!r}"
            )

    def filename_suffix(self) -> str:
        return "bsc"

    def title_suffix(self) -> str:
        return "channel BSC"

    def summary_lines(self) -> list[str]:
        return [
            "  Channel:                           BSC",
            f"  Channel output:                    {self.channel_output}",
        ]

    def theoretical_in_ber(self, grid: np.ndarray) -> np.ndarray:
        return np.asarray(grid, dtype=float)

    def instantiate(
        self,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> BscChannel:
        return BscChannel(tx_bits=tx_bits, llr_in=llr_in, is_azcw=is_azcw)


class BecChannel(_MemorylessChannelBase):
    """Runtime Binary Erasure Channel writing ternary values (-1, 0, +1)."""

    def run(self, param: float, rng: np.random.Generator) -> tuple[float, float]:
        """Erase bits independently with probability ``param`` (epsilon)."""
        epsilon = _validate_probability(param, 1.0, "BEC erasure probability")
        if self._tx_bits.size == 0:
            return 0.0, 0.0
        erased = rng.random(self._tx_bits.shape) < epsilon
        if self._is_azcw:
            self._llr.fill(1.0)
        else:
            self._llr[:] = 1.0 - 2.0 * (self._tx_bits != 0)
        self._llr[erased] = 0.0
        rate = float(np.mean(erased))
        return rate, rate


@dataclass(frozen=True)
class BecChannelDescriptor:
    """Descriptor for the Binary Erasure Channel (BEC)."""

    channel_output: str = "erasure"
    name: str = field(default="bec", init=False, repr=False)
    grid_spec: ChannelGridSpec = field(default=BEC_GRID_SPEC, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.channel_output not in _BEC_CHANNEL_OUTPUTS:
            raise ValueError(
                f"BEC channel output must be one of {_BEC_CHANNEL_OUTPUTS}, "
                f"got {self.channel_output!r}"
            )

    def filename_suffix(self) -> str:
        return "bec"

    def title_suffix(self) -> str:
        return "channel BEC"

    def summary_lines(self) -> list[str]:
        return [
            "  Channel:                           BEC",
            f"  Channel output:                    {self.channel_output}",
        ]

    def theoretical_in_ber(self, grid: np.ndarray) -> np.ndarray:
        return np.asarray(grid, dtype=float)

    def instantiate(
        self,
        tx_bits: np.ndarray,
        llr_in: np.ndarray,
        is_azcw: bool,
    ) -> BecChannel:
        return BecChannel(tx_bits=tx_bits, llr_in=llr_in, is_azcw=is_azcw)


def _build_awgn_descriptor(
    *, modulation: str | None, channel_output: str | None
) -> AwgnChannelDescriptor:
    if not modulation or not channel_output:
        raise ValueError(
            "AWGN channel requires non-empty 'modulation' and 'channel_output'"
        )
    return AwgnChannelDescriptor(modulation=modulation, channel_output=channel_output)


def _build_bsc_descriptor(
    *, modulation: str | None, channel_output: str | None
) -> BscChannelDescriptor:
    del modulation
    if channel_output is None:
        return BscChannelDescriptor()
    return BscChannelDescriptor(channel_output=channel_output)


def _build_bec_descriptor(
    *, modulation: str | None, channel_output: str | None
) -> BecChannelDescriptor:
    del modulation
    if channel_output is None:
        return BecChannelDescriptor()
    return BecChannelDescriptor(channel_output=channel_output)


_CHANNEL_REGISTRY: dict[str, Callable[..., ChannelDescriptor]] = {
    "awgn": _build_awgn_descriptor,
    "bsc": _build_bsc_descriptor,
    "bec": _build_bec_descriptor,
}


def create_channel_descriptor(
    channel: str = "awgn",
    *,
    modulation: str | None = None,
    channel_output: str | None = None,
) -> ChannelDescriptor:
    """Instantiate a channel descriptor by name from the channel registry."""
    if channel is not None and not isinstance(channel, str):
        raise TypeError(f"Channel name must be a string or None, got {type(channel).__name__}")
    normalized = (channel or "awgn").lower()
    builder = _CHANNEL_REGISTRY.get(normalized)
    if builder is None:
        supported = ", ".join(_CHANNEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown channel {channel!r}. Supported channels: {supported}"
        )
    return builder(modulation=modulation, channel_output=channel_output)
