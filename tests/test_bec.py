"""Unit and integration tests for BEC decoding, BecCodec, and end-to-end runs."""

import argparse
import contextlib
import io
import itertools
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from channels import BEC_GRID_SPEC
from codec_impl import BecCodec, instantiate_codec
from ldpc_common.alist import Alist
from ldpc_experiment import (
    LdpcDataEntry,
    LdpcExperimentInstance,
    LdpcExperimentSettings,
)
from ldpc_py.bec_decoder import ERASURE, BecDecoder
from ldpc_py.bin_ldpc_bec import BinLdpcBecDecoder
import ldpc_qc_matrix
from main import _needs_cpp_compile
from simulator_awgn_python.settings import Settings
from simulator_awgn_python.simulator import run_all_experiments


def _write_bec_code(directory: Path, pcm: np.ndarray, *, name: str = "test_bec", is_systematic: bool = False) -> Path:
    pcm_path = directory / f"{name}.alist"
    code_path = directory / f"{name}.json"
    Alist.write(pcm, pcm_path)
    code_path.write_text(
        json.dumps(
            {
                "name": name,
                "pcm": pcm_path.name,
                "punctured": 0,
                "is_systematic": is_systematic,
            }
        ),
        encoding="utf-8",
    )
    return code_path


@contextlib.contextmanager
def _capture_storage_log_handlers():
    logger = logging.getLogger("simulator_awgn_python.data_storage")
    existing = list(logger.handlers)
    try:
        yield
    finally:
        for handler in list(logger.handlers):
            if handler not in existing:
                logger.removeHandler(handler)
                handler.close()


class BecDecoderTest(unittest.TestCase):
    def test_recovers_over_two_synchronous_rounds(self):
        decoder = BecDecoder([[1, 1, 0], [0, 1, 1]])
        received = [1, ERASURE, ERASURE]
        np.testing.assert_array_equal(decoder.decode(received, 0), received)
        np.testing.assert_array_equal(decoder.decode(received, 1), [1, 1, ERASURE])
        np.testing.assert_array_equal(decoder.decode(received, 2), [1, 1, 1])

    def test_stopping_set_and_analytic_residual_erasure_rate(self):
        decoder = BecDecoder([[1, 1]])
        np.testing.assert_array_equal(
            decoder.decode([ERASURE, ERASURE]), [ERASURE, ERASURE]
        )

        for epsilon in (0.0, 0.25, 0.5, 0.75, 1.0):
            residual_rate = 0.0
            for mask in itertools.product((False, True), repeat=2):
                probability = epsilon ** sum(mask) * (1.0 - epsilon) ** (2 - sum(mask))
                decoded = decoder.decode(
                    [ERASURE if erased else 0 for erased in mask], 1
                )
                residual_rate += probability * np.mean(decoded == ERASURE)
            self.assertAlmostEqual(residual_rate, epsilon ** 2)

    def test_parity_violation_and_validation(self):
        decoder = BecDecoder([[1, 1]])
        with self.assertRaises(ValueError):
            decoder.decode([1, 0])

        conflict_decoder = BecDecoder([[1, 1, 0], [0, 1, 1]])
        with self.assertRaises(ValueError):
            conflict_decoder.decode([1, ERASURE, 0], 1)

        with self.assertRaises(ValueError):
            decoder.decode([0, 0], max_iterations=-1)
        with self.assertRaises(ValueError):
            decoder.decode([0, 2])
        with self.assertRaises(ValueError):
            BecDecoder([[0, 2]])


class BinLdpcBecAndCodecTest(unittest.TestCase):
    def test_instantiate_codec_and_azcw_convergence_vs_stopping_set(self):
        pcm = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_bec_code(tmp_path, pcm, is_systematic=False)
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            codec = instantiate_codec(
                type="BecCodec",
                src_dir=str(tmp_path),
                code=code_path.name,
                n_iterations=5,
            )
            self.assertIsInstance(codec, BecCodec)
            self.assertEqual(codec.algorithm, "bec")
            self.assertIsInstance(codec.decoder_impl, BinLdpcBecDecoder)

            with self.assertRaises(ValueError):
                instantiate_codec(
                    type="BecCodec",
                    src_dir=str(tmp_path),
                    code=code_path.name,
                    algorithm="min-sum",
                )

            settings = LdpcExperimentSettings(
                channel="bec",
                data_dir=str(data_dir),
                codec={
                    "type": "BecCodec",
                    "src_dir": str(tmp_path),
                    "code": code_path.name,
                    "n_iterations": 5,
                },
            )
            instance = LdpcExperimentInstance(settings)

            # Single erasure in each component recovers in 1 round (< n_iterations).
            instance.llr_in[:] = [1.0, 0.0, 1.0, 0.0]
            n_iter_ok = instance.codec.decode(instance.llr_in, instance.llr_out)
            self.assertEqual(n_iter_ok, 1)
            self.assertLess(n_iter_ok, instance.codec.n_iterations)
            self.assertEqual(instance.output_ber(n_iter_ok), 0.0)
            np.testing.assert_array_equal(instance.llr_out, [1.0, 1.0, 1.0, 1.0])

            # Stopping set {0, 1} cannot peel; decode returns n_iterations so
            # output_ber evaluates residual erasure rate (2/4 = 0.5) instead of 0.0.
            instance.llr_in[:] = [0.0, 0.0, 1.0, 1.0]
            n_iter_stop = instance.codec.decode(instance.llr_in, instance.llr_out)
            self.assertEqual(n_iter_stop, instance.codec.n_iterations)
            self.assertAlmostEqual(instance.output_ber(n_iter_stop), 0.5)
            np.testing.assert_array_equal(instance.llr_out, [0.0, 0.0, 1.0, 1.0])

    def test_is_systematic_true_vs_false(self):
        pcm = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            code_nonsys = _write_bec_code(
                tmp_path, pcm, name="nonsys", is_systematic=False
            )
            code_sys = _write_bec_code(tmp_path, pcm, name="sys", is_systematic=True)

            inst_nonsys = LdpcExperimentInstance(
                LdpcExperimentSettings(
                    channel="bec",
                    data_dir=str(data_dir),
                    codec={
                        "type": "BecCodec",
                        "src_dir": str(tmp_path),
                        "code": code_nonsys.name,
                        "n_iterations": 5,
                    },
                )
            )
            inst_sys = LdpcExperimentInstance(
                LdpcExperimentSettings(
                    channel="bec",
                    data_dir=str(data_dir),
                    codec={
                        "type": "BecCodec",
                        "src_dir": str(tmp_path),
                        "code": code_sys.name,
                        "n_iterations": 5,
                    },
                )
            )

            # Erasures on first k=2 systematic positions: nonsys=0.5, sys=1.0.
            for inst in (inst_nonsys, inst_sys):
                inst.llr_in[:] = [0.0, 0.0, 1.0, 1.0]
            n_nonsys = inst_nonsys.codec.decode(inst_nonsys.llr_in, inst_nonsys.llr_out)
            n_sys = inst_sys.codec.decode(inst_sys.llr_in, inst_sys.llr_out)
            self.assertAlmostEqual(inst_nonsys.output_ber(n_nonsys), 0.5)
            self.assertAlmostEqual(inst_sys.output_ber(n_sys), 1.0)

            # Erasures only on parity positions [2, 3]: nonsys=0.5, sys=0.0.
            for inst in (inst_nonsys, inst_sys):
                inst.llr_in[:] = [1.0, 1.0, 0.0, 0.0]
            n_nonsys = inst_nonsys.codec.decode(inst_nonsys.llr_in, inst_nonsys.llr_out)
            n_sys = inst_sys.codec.decode(inst_sys.llr_in, inst_sys.llr_out)
            self.assertAlmostEqual(inst_nonsys.output_ber(n_nonsys), 0.5)
            self.assertAlmostEqual(inst_sys.output_ber(n_sys), 0.0)

    def test_non_azcw_decoding_and_output_ber(self):
        pcm = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
        decoder = BinLdpcBecDecoder(
            pcm=pcm,
            block_length=4,
            n_checks=2,
            n_iterations=5,
            is_systematic=False,
            is_azcw=False,
        )
        tx_bits = np.array([1, 1, 0, 0], dtype=np.uint8)
        llr_in = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        llr_out = np.zeros(4, dtype=np.float32)
        n_iter = decoder.decode(llr_in, llr_out)
        self.assertEqual(n_iter, 1)
        np.testing.assert_array_equal(llr_out, [-1.0, -1.0, 1.0, 1.0])
        self.assertEqual(decoder.output_ber(llr_out, tx_bits, n_iter), 0.0)

        # Partial erasure with stopping set [0, 1] on non-zero codeword.
        llr_stop = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        n_iter_stop = decoder.decode(llr_stop, llr_out)
        self.assertEqual(n_iter_stop, 5)
        self.assertAlmostEqual(decoder.output_ber(llr_out, tx_bits, n_iter_stop), 0.5)


class BecQcConfigTest(unittest.TestCase):
    def test_qc_matrix_matches_experiment_bec_json(self):
        repo_root = Path(__file__).resolve().parent.parent
        cfg_path = repo_root / "experiments" / "experiment_bec.json"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.assertEqual(raw_cfg["channel"], "bec")
        self.assertEqual(raw_cfg["experiment"]["codec"]["type"], "BecCodec")
        self.assertEqual(
            raw_cfg["experiment"]["codec"]["code"], "peg_regular_3_6_5x10_Zc1024.json"
        )
        self.assertEqual(raw_cfg["simulation"]["epsilon_range"], "0.1:0.1:0.9")
        self.assertFalse(_needs_cpp_compile(raw_cfg))

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tmp_proto_dir = tmp_path / "ldpc_qc_data"
            tmp_codes = tmp_path / "codes"
            tmp_data = tmp_path / "data"
            tmp_proto_dir.mkdir()
            tmp_data.mkdir()

            shifts = np.full((5, 10), -1, dtype=np.int64)
            for col in range(10):
                for offset in range(3):
                    shifts[(col + offset) % 5, col] = (col * 17 + offset) % 1024
            np.savetxt(tmp_proto_dir / "peg_regular_3_6_5x10.txt", shifts, fmt="%d")

            orig_proto = ldpc_qc_matrix.PROTOGRAPH_DIRECTORY
            orig_codes = ldpc_qc_matrix.CODES_DIRECTORY
            try:
                ldpc_qc_matrix.PROTOGRAPH_DIRECTORY = tmp_proto_dir
                ldpc_qc_matrix.CODES_DIRECTORY = tmp_codes
                generated_json = ldpc_qc_matrix.generate_qc_code(
                    "peg_regular_3_6_5x10.txt", 1024
                )
            finally:
                ldpc_qc_matrix.PROTOGRAPH_DIRECTORY = orig_proto
                ldpc_qc_matrix.CODES_DIRECTORY = orig_codes

            self.assertEqual(generated_json.name, raw_cfg["experiment"]["codec"]["code"])
            code_meta = json.loads(generated_json.read_text(encoding="utf-8"))
            self.assertEqual(code_meta["name"], "peg_regular_3_6_5x10_Zc1024")
            self.assertTrue((tmp_codes / code_meta["pcm"]).is_file())

            temp_cfg = json.loads(json.dumps(raw_cfg))
            temp_cfg["experiment"]["codec"]["src_dir"] = str(tmp_codes)
            temp_cfg["experiment"]["data_dir"] = str(tmp_data)
            temp_cfg["simulation"]["log_file"] = ""
            temp_cfg_path = tmp_path / "experiment_bec_tmp.json"
            temp_cfg_path.write_text(json.dumps(temp_cfg), encoding="utf-8")

            settings = Settings(str(temp_cfg_path), LdpcExperimentSettings)
            self.assertIs(settings.simulation.grid_spec, BEC_GRID_SPEC)
            np.testing.assert_allclose(
                settings.simulation.param_array,
                np.arange(0.9, 0.05, -0.1),
            )
            _, exp = settings.next_experiment(print_exp=False, print_vis=False)
            self.assertEqual(exp.channel_desc.name, "bec")
            self.assertEqual(exp.inf_bits_count, 5120)
            self.assertTrue(exp.filename.endswith("_bec.pickle"))


class BecEndToEndTest(unittest.TestCase):
    def test_end_to_end_bec_run_all_experiments(self):
        pcm = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_bec_code(tmp_path, pcm, name="bec_pair")
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            log_path = tmp_path / "sim_bec.log"

            cfg_path = tmp_path / "bec_e2e.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "channel": "bec",
                        "experiment": {
                            "data_dir": str(data_dir),
                            "codec": {
                                "type": "BecCodec",
                                "src_dir": str(tmp_path),
                                "code": code_path.name,
                                "n_iterations": 5,
                            },
                        },
                        "simulation": {
                            "n_workers": 1,
                            "epsilon_range": "0.2:0.3:0.8",
                            "max_errors": 100,
                            "min_error_prob": 1e-4,
                            "chunk_size": 5,
                            "max_experiments": 500,
                            "log_file": str(log_path),
                        },
                    }
                ),
                encoding="utf-8",
            )

            args = argparse.Namespace(
                config=str(cfg_path), run_plots=False, stop_plots=False
            )
            with _capture_storage_log_handlers():
                with contextlib.redirect_stdout(io.StringIO()):
                    run_all_experiments(
                        LdpcExperimentSettings,
                        LdpcExperimentInstance,
                        LdpcDataEntry,
                        args=args,
                    )

            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("Scheduled epsilon 0.800000", log_text)
            self.assertIn("Scheduled epsilon 0.500000", log_text)
            self.assertIn("Scheduled epsilon 0.200000", log_text)
            self.assertLess(
                log_text.index("Scheduled epsilon 0.800000"),
                log_text.index("Scheduled epsilon 0.500000"),
            )
            self.assertLess(
                log_text.index("Scheduled epsilon 0.500000"),
                log_text.index("Scheduled epsilon 0.200000"),
            )

            pickle_files = list(data_dir.glob("*_bec.pickle"))
            txt_files = list(data_dir.glob("*_bec.txt"))
            self.assertEqual(len(pickle_files), 1)
            self.assertEqual(len(txt_files), 1)

            df = pd.read_csv(txt_files[0], sep=" ")
            for column in ("epsilon", "in_ber_ref", "fer", "ber", "fer_fit", "ber_fit"):
                self.assertIn(column, df.columns)
            np.testing.assert_allclose(df["epsilon"], [0.2, 0.5, 0.8])
            np.testing.assert_allclose(df["in_ber_ref"], df["epsilon"])
            self.assertTrue(np.all((df["fer"] > 0.0) & (df["fer"] <= 1.0)))
            self.assertTrue(np.all((df["ber"] > 0.0) & (df["ber"] <= df["fer"])))
            self.assertLess(df["fer"].iloc[0], df["fer"].iloc[1])
            self.assertLess(df["fer"].iloc[1], df["fer"].iloc[2])
            self.assertLess(df["ber"].iloc[0], df["ber"].iloc[1])
            self.assertLess(df["ber"].iloc[1], df["ber"].iloc[2])
            self.assertTrue(np.all(np.isfinite(df["fer_fit"])))
            self.assertTrue(np.all(np.isfinite(df["ber_fit"])))


if __name__ == "__main__":
    unittest.main()
