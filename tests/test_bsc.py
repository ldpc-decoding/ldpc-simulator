"""Unit and integration tests for BSC simulation, scheduling, and AWGN compatibility."""

import argparse
import contextlib
import io
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from channels import AWGN_GRID_SPEC, BSC_GRID_SPEC, BscChannelDescriptor
from ldpc_common.alist import Alist
from ldpc_experiment import (
    LdpcDataEntry,
    LdpcExperimentInstance,
    LdpcExperimentSettings,
)
from main import _needs_cpp_compile
from simulator_awgn_python.channel import Modulation, lib_compile as chan_compile
from simulator_awgn_python.data_storage import DataStorage
from simulator_awgn_python.postprocessing import PostProcessing
from simulator_awgn_python.settings import (
    PostprocessingSettings,
    Settings,
    SimulationSettings,
    _normalize_simulation_dict,
)
from simulator_awgn_python.simulator import run_all_experiments
from simulator_awgn_python.tools import save_pickle


def _small_regular_pcm():
    """Return a deterministic (6, 12) weight-3 regular parity-check matrix."""
    pcm = np.zeros((6, 12), dtype=np.uint8)
    for col in range(12):
        pcm[col % 6, col] = 1
        pcm[(col + 1) % 6, col] = 1
        pcm[(col + 3) % 6, col] = 1
    return pcm


def _write_temp_code(directory: Path, name: str = "test_bsc_code") -> Path:
    pcm_path = directory / f"{name}.alist"
    code_path = directory / f"{name}.json"
    Alist.write(_small_regular_pcm(), pcm_path)
    code_path.write_text(
        json.dumps(
            {
                "name": name,
                "pcm": pcm_path.name,
                "punctured": 0,
                "is_systematic": False,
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


class BscSettingsTest(unittest.TestCase):
    def _base_config(self, code_dir: Path, code_name: str, sim_section: dict, **extra):
        cfg = {
            "channel": "bsc",
            "experiment": {
                "codec": {
                    "type": "BinaryLdpcCodec",
                    "algorithm": "gallager a",
                    "src_dir": str(code_dir),
                    "code": code_name,
                    "n_iterations": 20,
                    "llr_type": "float32",
                }
            },
            "simulation": sim_section,
        }
        cfg.update(extra)
        return cfg

    def test_settings_loads_bsc_short_range_and_list_syntax(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_temp_code(tmp_path)
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            short_cfg_path = tmp_path / "short.json"
            short_cfg = self._base_config(
                tmp_path,
                code_path.name,
                {
                    "tau_range": "0.02:0.01:0.05",
                    "max_errors": 20,
                    "max_experiments": 200,
                    "min_error_prob": 1e-3,
                    "n_workers": 1,
                    "log_file": "",
                },
            )
            short_cfg["experiment"]["data_dir"] = str(data_dir)
            short_cfg_path.write_text(json.dumps(short_cfg), encoding="utf-8")

            settings = Settings(str(short_cfg_path), LdpcExperimentSettings)
            self.assertIs(settings.simulation.grid_spec, BSC_GRID_SPEC)
            np.testing.assert_allclose(
                settings.simulation.param_array, [0.05, 0.04, 0.03, 0.02]
            )
            _, exp = settings.next_experiment(print_exp=False, print_vis=False)
            self.assertEqual(exp.channel_desc.name, "bsc")
            self.assertTrue(exp.filename.endswith("_bsc.pickle"))

            list_cfg_path = tmp_path / "list.json"
            list_cfg = self._base_config(
                tmp_path,
                code_path.name,
                {
                    "tau_range": [0.02, 0.03, 0.05],
                    "max_errors": 20,
                    "max_experiments": 200,
                    "min_error_prob": 1e-3,
                    "n_workers": 1,
                    "log_file": "",
                },
            )
            list_cfg["experiment"]["data_dir"] = str(data_dir)
            list_cfg_path.write_text(json.dumps(list_cfg), encoding="utf-8")

            list_settings = Settings(str(list_cfg_path), LdpcExperimentSettings)
            np.testing.assert_allclose(
                list_settings.simulation.param_array, [0.05, 0.03, 0.02]
            )

    def test_settings_rejects_mismatched_range_keys(self):
        with self.assertRaises(ValueError):
            _normalize_simulation_dict(
                {
                    "snr_range": "-2:2",
                    "max_errors": 10,
                    "max_experiments": 100,
                    "min_error_prob": 1e-3,
                },
                BSC_GRID_SPEC,
            )
        with self.assertRaises(ValueError):
            _normalize_simulation_dict(
                {
                    "tau_range": "0.01:0.01:0.05",
                    "max_errors": 10,
                    "max_experiments": 100,
                    "min_error_prob": 1e-3,
                },
                AWGN_GRID_SPEC,
            )

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_temp_code(tmp_path)
            data_dir = tmp_path / "data"
            data_dir.mkdir()

            bsc_with_snr = tmp_path / "bsc_with_snr.json"
            bsc_with_snr.write_text(
                json.dumps(
                    {
                        "channel": "bsc",
                        "experiment": {
                            "data_dir": str(data_dir),
                            "codec": {
                                "type": "BinaryLdpcCodec",
                                "algorithm": "gallager a",
                                "src_dir": str(tmp_path),
                                "code": code_path.name,
                                "n_iterations": 20,
                            },
                        },
                        "simulation": {
                            "snr_range": "-2:0",
                            "max_errors": 10,
                            "max_experiments": 100,
                            "min_error_prob": 1e-3,
                            "log_file": "",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    Settings(str(bsc_with_snr), LdpcExperimentSettings)

            awgn_with_tau = tmp_path / "awgn_with_tau.json"
            awgn_with_tau.write_text(
                json.dumps(
                    {
                        "experiment": {
                            "data_dir": str(data_dir),
                            "modulation": "bpsk",
                            "channel_output": "hard",
                            "codec": {
                                "type": "BinaryLdpcCodec",
                                "algorithm": "gallager a",
                                "src_dir": str(tmp_path),
                                "code": code_path.name,
                                "n_iterations": 20,
                            },
                        },
                        "simulation": {
                            "tau_range": "0.02:0.01:0.05",
                            "max_errors": 10,
                            "max_experiments": 100,
                            "min_error_prob": 1e-3,
                            "log_file": "",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    Settings(str(awgn_with_tau), LdpcExperimentSettings)

    def test_repo_bsc_gallager_a_config_loads(self):
        repo_root = Path(__file__).resolve().parent.parent
        cfg_path = repo_root / "experiments" / "experiment_bsc_gallager_a.json"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertFalse(_needs_cpp_compile(raw_cfg))

        settings = Settings(str(cfg_path), LdpcExperimentSettings)
        self.assertIs(settings.simulation.grid_spec, BSC_GRID_SPEC)
        self.assertEqual(settings.simulation.param_range, "0.02:0.005:0.06")
        self.assertEqual(len(settings.simulation.param_array), 9)
        self.assertAlmostEqual(settings.simulation.param_array[0], 0.06)
        self.assertAlmostEqual(settings.simulation.param_array[-1], 0.02)

        _, exp = settings.next_experiment(print_exp=False, print_vis=False)
        self.assertEqual(exp.channel_desc.name, "bsc")
        self.assertTrue(exp.filename.endswith("_bsc.pickle"))


class BscDataStorageSchedulingTest(unittest.TestCase):
    def test_scheduling_order_and_look_ahead_toward_smaller_tau(self):
        sim_settings = SimulationSettings(
            param_range="0.02:0.01:0.05",
            max_errors=10,
            max_experiments=100,
            min_error_prob=0.05,
            look_ahead=1,
            errors_per_batch=5,
            grid_spec=BSC_GRID_SPEC,
            log_file="",
        )
        np.testing.assert_allclose(sim_settings.param_array, [0.05, 0.04, 0.03, 0.02])

        with TemporaryDirectory() as tmp:
            storage_path = str(Path(tmp) / "bsc_sched.pickle")
            storage = DataStorage(LdpcDataEntry, sim_settings, filename=storage_path)

            # Initially look_ahead=1 enables index 0 (0.05) and index 1 (0.04).
            self.assertEqual(
                [s.state for s in storage.s_entries],
                [
                    DataStorage.SchedulingState.PENDING,
                    DataStorage.SchedulingState.PENDING,
                    DataStorage.SchedulingState.IDLE,
                    DataStorage.SchedulingState.IDLE,
                ],
            )

            first_point, _ = storage.request_batch()
            self.assertAlmostEqual(first_point, 0.05)

            storage.update(
                [
                    LdpcDataEntry(
                        in_be_cum=0.5,
                        in_se_cum=0.5,
                        be_cum=0.2,
                        fe_cum=2,
                        tests=10,
                        n_iter=5,
                        iter_pdf=np.zeros(21, dtype=np.int32),
                    )
                ],
                first_point,
            )
            second_point, _ = storage.request_batch()
            self.assertAlmostEqual(second_point, 0.04)

            # Updating 0.04 with error prob 0.2 >= min_error_prob advances look_ahead to 0.03.
            storage.update(
                [
                    LdpcDataEntry(
                        in_be_cum=0.4,
                        in_se_cum=0.4,
                        be_cum=0.2,
                        fe_cum=2,
                        tests=10,
                        n_iter=5,
                        iter_pdf=np.zeros(21, dtype=np.int32),
                    )
                ],
                second_point,
            )
            self.assertEqual(
                storage.s_entries[2].state, DataStorage.SchedulingState.PENDING
            )
            self.assertEqual(
                storage.s_entries[3].state, DataStorage.SchedulingState.IDLE
            )

            third_point, _ = storage.request_batch()
            self.assertAlmostEqual(third_point, 0.03)
            storage.update(
                [
                    LdpcDataEntry(
                        in_be_cum=0.3,
                        in_se_cum=0.3,
                        be_cum=0.2,
                        fe_cum=2,
                        tests=10,
                        n_iter=5,
                        iter_pdf=np.zeros(21, dtype=np.int32),
                    )
                ],
                third_point,
            )
            self.assertEqual(
                storage.s_entries[3].state, DataStorage.SchedulingState.PENDING
            )


class BscPostProcessingTest(unittest.TestCase):
    def test_postprocessing_tau_column_and_bernoulli_fit_skips_high_tau(self):
        taus = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
        tests = np.full(6, 1000, dtype=int)
        fe_counts = np.array([20, 80, 250, 600, 970, 990], dtype=int)
        be_counts = np.array([4.0, 15.0, 50.0, 150.0, 300.0, 400.0])

        with TemporaryDirectory() as tmp:
            pickle_path = str(Path(tmp) / "results_bsc.pickle")
            payload = {
                float(tau): {
                    "in_be_cum": float(tau * n_tests),
                    "in_se_cum": float(tau * n_tests),
                    "be_cum": float(be_cum),
                    "fe_cum": int(fe_cum),
                    "tests": int(n_tests),
                }
                for tau, n_tests, fe_cum, be_cum in zip(
                    taus, tests, fe_counts, be_counts
                )
            }
            save_pickle(pickle_path, payload)

            postproc = PostProcessing(
                pickle_path,
                BscChannelDescriptor(),
                PostprocessingSettings(pe_threshold=0.95),
            )
            df = postproc.get()

            self.assertIn("tau", df.columns)
            self.assertNotIn("snr", df.columns)
            np.testing.assert_allclose(df["tau"], taus)
            np.testing.assert_allclose(df["in_ber_ref"], taus)

            # High-tau points (0.05, 0.06) exceed pe_threshold=0.95 and remain raw.
            np.testing.assert_allclose(df["fer_fit"].iloc[-2:], [0.97, 0.99])
            self.assertTrue(np.all(np.isfinite(df["fer_fit"])))
            self.assertTrue(np.all((df["fer_fit"] > 0.0) & (df["fer_fit"] < 1.0)))
            self.assertTrue(np.all(np.isfinite(df["ber_fit"])))

            # Verify skipping stops at the cleanest point above pe_threshold when
            # scanning from highest tau toward lowest tau.
            mixed_errors = np.array([20, 80, 250, 600, 980, 900], dtype=float)
            fit = postproc.get_bernoulli_fit(
                taus, mixed_errors, tests.astype(float), higher_is_cleaner=False
            )
            np.testing.assert_allclose(fit[-2:], [0.98, 0.90])
            self.assertTrue(np.all(np.isfinite(fit)))


class BscEndToEndTest(unittest.TestCase):
    def test_end_to_end_bsc_run_all_experiments(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_temp_code(tmp_path)
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            log_path = tmp_path / "sim_bsc.log"

            cfg_path = tmp_path / "bsc_e2e.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "channel": "bsc",
                        "experiment": {
                            "data_dir": str(data_dir),
                            "codec": {
                                "type": "BinaryLdpcCodec",
                                "algorithm": "gallager a",
                                "src_dir": str(tmp_path),
                                "code": code_path.name,
                                "n_iterations": 20,
                                "llr_type": "float32",
                            },
                        },
                        "simulation": {
                            "n_workers": 1,
                            "tau_range": "0.04:0.04:0.16",
                            "max_errors": 50,
                            "min_error_prob": 1e-4,
                            "chunk_size": 10,
                            "max_experiments": 400,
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

            pickle_files = list(data_dir.glob("*_bsc.pickle"))
            txt_files = list(data_dir.glob("*_bsc.txt"))
            self.assertEqual(len(pickle_files), 1)
            self.assertEqual(len(txt_files), 1)

            df = pd.read_csv(txt_files[0], sep=" ")
            for column in ("tau", "in_ber_ref", "fer", "ber", "fer_fit", "ber_fit"):
                self.assertIn(column, df.columns)
            np.testing.assert_allclose(df["tau"], [0.04, 0.08, 0.12, 0.16])
            np.testing.assert_allclose(df["in_ber_ref"], df["tau"])
            self.assertTrue(np.all(np.isfinite(df["fer_fit"])))
            self.assertTrue(np.all(np.isfinite(df["ber_fit"])))
            self.assertTrue(np.all((df["fer"] > 0.0) & (df["fer"] <= 1.0)))
            self.assertTrue(np.all((df["ber"] > 0.0) & (df["ber"] <= df["fer"])))

            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("Scheduled tau 0.160000", log_text)
            self.assertIn("Scheduled tau 0.040000", log_text)
            self.assertLess(
                log_text.index("Scheduled tau 0.160000"),
                log_text.index("Scheduled tau 0.040000"),
            )


class AwgnBackwardCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib_path = (
            Path(__file__).resolve().parent.parent
            / "simulator_awgn_python"
            / "channel_impl.so"
        )
        if not lib_path.is_file():
            chan_compile()

    def test_awgn_config_without_channel_key(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_path = _write_temp_code(tmp_path, name="test_awgn_compat")
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            log_path = tmp_path / "sim_awgn.log"

            cfg_path = tmp_path / "awgn_legacy.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "experiment": {
                            "data_dir": str(data_dir),
                            "modulation": "bpsk",
                            "channel_output": "soft",
                            "codec": {
                                "type": "BinaryLdpcCodec",
                                "algorithm": "gallager a",
                                "src_dir": str(tmp_path),
                                "code": code_path.name,
                                "n_iterations": 20,
                                "llr_type": "float32",
                            },
                        },
                        "simulation": {
                            "n_workers": 1,
                            "snr_range": "-6:3:0",
                            "max_errors": 40,
                            "min_error_prob": 1e-4,
                            "chunk_size": 10,
                            "max_experiments": 300,
                            "log_file": str(log_path),
                        },
                    }
                ),
                encoding="utf-8",
            )

            settings = Settings(str(cfg_path), LdpcExperimentSettings)
            self.assertIs(settings.simulation.grid_spec, AWGN_GRID_SPEC)
            _, exp = settings.next_experiment(print_exp=False, print_vis=False)
            self.assertEqual(exp.channel_desc.name, "awgn")
            self.assertTrue(exp.filename.endswith("_bpsk_soft.pickle"))

            instance = LdpcExperimentInstance(exp)
            single = instance.run(0.0, np.random.default_rng(7))
            self.assertIsInstance(single, LdpcDataEntry)
            self.assertEqual(single.tests, 1)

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

            self.assertTrue(Path(exp.filename).is_file())
            txt_path = Path(exp.filename).with_suffix(".txt")
            self.assertTrue(txt_path.is_file())

            df = pd.read_csv(txt_path, sep=" ")
            self.assertIn("snr", df.columns)
            np.testing.assert_allclose(df["snr"], [-6.0, -3.0, 0.0])
            np.testing.assert_allclose(
                df["in_ber_ref"],
                Modulation("bpsk").get_ber(df["snr"].to_numpy()),
                rtol=1e-6,
            )
            self.assertTrue(np.all(np.isfinite(df["fer_fit"])))
            self.assertTrue(np.all(np.isfinite(df["ber_fit"])))

            postproc = PostProcessing(
                exp.filename, exp.channel_desc, settings.postproc
            )
            self.assertTrue(postproc.txt_filename().endswith("_bpsk_soft.txt"))
            pp_df = postproc.get()
            np.testing.assert_allclose(
                pp_df["in_ber_ref"],
                Modulation("bpsk").get_ber(pp_df["snr"].to_numpy()),
            )


if __name__ == "__main__":
    unittest.main()
