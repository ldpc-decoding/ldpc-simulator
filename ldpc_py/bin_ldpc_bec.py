"""BEC peeling decoder adapter conforming to ``BinLdpcDecoderBase``."""

import numpy as np

from ldpc_common.alist import Alist
from .bec_decoder import ERASURE, BecDecoder
from .bin_ldpc import BinLdpcDecoderBase


class BinLdpcBecDecoder(BinLdpcDecoderBase):
    """Adapter wrapping ``BecDecoder`` for the LDPC simulator decoder interface."""

    def __init__(
        self,
        alist_filename=None,
        pcm=None,
        block_length=None,
        n_checks=None,
        n_iterations=50,
        is_systematic=False,
        is_azcw=False,
    ):
        if (
            isinstance(n_iterations, bool)
            or not isinstance(n_iterations, (int, np.integer))
            or n_iterations <= 0
        ):
            raise ValueError("n_iterations must be a positive integer")

        if pcm is None:
            if alist_filename is None:
                raise ValueError("Either 'alist_filename' or 'pcm' must be provided")
            if block_length is None or n_checks is None:
                pcm = Alist.read(alist_filename)
                n_checks = pcm.shape[0] if n_checks is None else n_checks
                block_length = pcm.shape[1] if block_length is None else block_length
        else:
            pcm_arr = np.asarray(pcm)
            if pcm_arr.ndim != 2:
                raise ValueError("Parity-check matrix must be two-dimensional")
            n_checks = pcm_arr.shape[0] if n_checks is None else n_checks
            block_length = pcm_arr.shape[1] if block_length is None else block_length

        super().__init__(
            alist_filename,
            pcm=pcm,
            block_length=block_length,
            n_checks=n_checks,
            n_iterations=int(n_iterations),
            is_systematic=is_systematic,
        )
        self.is_azcw = bool(is_azcw)
        self._decoder = BecDecoder(self.pcm)

    def decode(self, llr_in, llr_out, rng=None):
        """Decode ternary erasure input ``llr_in`` into ``llr_out`` and return iterations."""
        del rng
        llr_in_arr = np.asarray(llr_in)
        if llr_in_arr.shape != (self.block_length,):
            raise ValueError(
                f"Expected llr_in shape {(self.block_length,)}, got {llr_in_arr.shape}"
            )
        if llr_out.shape != (self.block_length,):
            raise ValueError(
                f"Expected llr_out shape {(self.block_length,)}, got {llr_out.shape}"
            )
        if np.any(np.isnan(llr_in_arr)):
            raise ValueError("Input LLR values must not contain NaN")

        received = np.full(self.block_length, ERASURE, dtype=np.int8)
        received[llr_in_arr > 0] = 0
        received[llr_in_arr < 0] = 1

        decoded, iterations = self._decoder._decode_with_iterations(
            received,
            max_iterations=self.n_iterations,
        )

        llr_out.fill(0.0)
        llr_out[decoded == 0] = 1.0
        llr_out[decoded == 1] = -1.0

        # Only report early exit (< n_iterations) when no erasures remain, because
        # LdpcExperimentInstance.output_ber short-circuits to 0.0 on early AZCW exit.
        converged = np.all(decoded != ERASURE) and (
            not self.is_azcw or not np.any(decoded)
        )
        return int(iterations) if converged else int(self.n_iterations)

    def output_ber(self, llr_out, tx_bits, _n_iter):
        """Return fraction of positions that are erased or decoded incorrectly."""
        out = np.asarray(llr_out)
        target = np.asarray(tx_bits)
        if self.is_systematic:
            k = self.block_length - self.n_checks
            if k <= 0:
                raise ValueError(
                    f"Systematic BER evaluation requires block_length > n_checks, "
                    f"got {self.block_length} <= {self.n_checks}"
                )
            out = out[:k]
            target = target[:k]
        unresolved = (out == 0) | ((out < 0) != (target != 0))
        return float(np.mean(unresolved))
