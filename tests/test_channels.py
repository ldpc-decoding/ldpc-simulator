"""Unit tests for channel abstractions, grid specs, and range parsing."""

import os
import unittest

import numpy as np

from channels import (
    AWGN_GRID_SPEC,
    BEC_GRID_SPEC,
    BSC_GRID_SPEC,
    AwgnChannel,
    AwgnChannelDescriptor,
    BecChannel,
    BecChannelDescriptor,
    BscChannel,
    BscChannelDescriptor,
    ChannelGridSpec,
    create_channel_descriptor,
)
from simulator_awgn_python.channel import Modulation, lib_compile as chan_compile
from simulator_awgn_python.tools import read_array


class ReadArrayTest(unittest.TestCase):
    def test_short_decimal_step_ranges(self):
        np.testing.assert_allclose(
            read_array("0.02:0.005:0.06"),
            [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06],
        )
        np.testing.assert_allclose(
            read_array("0.01:0.01:0.05"),
            [0.01, 0.02, 0.03, 0.04, 0.05],
        )
        arr = read_array("-10:0.1:10")
        self.assertEqual(arr.shape, (201,))
        self.assertAlmostEqual(arr[0], -10.0)
        self.assertAlmostEqual(arr[-1], 10.0)

    def test_two_part_and_descending_ranges(self):
        int_arr = read_array("-5:5")
        self.assertTrue(np.issubdtype(int_arr.dtype, np.integer))
        np.testing.assert_array_equal(int_arr, np.arange(-5, 6))

        np.testing.assert_allclose(read_array("0.5:2.5"), [0.5, 1.5, 2.5])
        np.testing.assert_allclose(
            read_array("0.5:-0.1:0.1"), [0.5, 0.4, 0.3, 0.2, 0.1]
        )

    def test_scalars_lists_and_arrays(self):
        np.testing.assert_allclose(read_array("0.03"), [0.03])
        np.testing.assert_array_equal(read_array("5"), [5])
        np.testing.assert_allclose(read_array(0.03), [0.03])
        np.testing.assert_array_equal(read_array(5), [5])
        np.testing.assert_allclose(read_array([0.01, 0.03, 0.05]), [0.01, 0.03, 0.05])
        np.testing.assert_allclose(read_array(np.array([0.2, 0.4])), [0.2, 0.4])

    def test_empty_and_wrong_direction_ranges(self):
        self.assertIsNone(read_array(""))
        self.assertIsNone(read_array([]))
        self.assertEqual(read_array("5:2").size, 0)
        self.assertEqual(read_array("0.5:0.1:0.1").size, 0)
        self.assertEqual(read_array("0.1:-0.1:0.5").size, 0)

    def test_invalid_inputs_raise_value_error(self):
        invalid_values = [
            True,
            False,
            None,
            {},
            "1:0:5",
            "1:2:3:4",
            "nan:1",
            "0:inf",
            "0:nan:1",
            "0:0.1:inf",
            "not_a_number",
            [[1, 2]],
            np.ones((2, 2)),
        ]
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    read_array(value)


class ChannelGridSpecTest(unittest.TestCase):
    def test_sort_for_scheduler(self):
        awgn_input = np.array([2.0, -1.0, 0.5])
        np.testing.assert_allclose(
            AWGN_GRID_SPEC.sort_for_scheduler(awgn_input), [-1.0, 0.5, 2.0]
        )
        np.testing.assert_allclose(awgn_input, [2.0, -1.0, 0.5])

        bsc_input = np.array([0.01, 0.05, 0.03])
        np.testing.assert_allclose(
            BSC_GRID_SPEC.sort_for_scheduler(bsc_input), [0.05, 0.03, 0.01]
        )

        bec_input = np.array([0.1, 0.9, 0.5])
        np.testing.assert_allclose(
            BEC_GRID_SPEC.sort_for_scheduler(bec_input), [0.9, 0.5, 0.1]
        )

        custom = ChannelGridSpec(
            param_name="p",
            range_keys=("p_range",),
            precision_keys=("p_precision",),
            axis_label="p",
            in_ber_label="p",
            higher_is_cleaner=False,
        )
        np.testing.assert_allclose(
            custom.sort_for_scheduler(np.array([0.2, 0.8])), [0.8, 0.2]
        )

    def test_validate_values_closed_bounds_and_finiteness(self):
        AWGN_GRID_SPEC.validate_values(np.array([-20.0, 0.0, 15.0]))
        BSC_GRID_SPEC.validate_values(np.array([0.0, 0.25, 0.5]))
        BEC_GRID_SPEC.validate_values(np.array([0.0, 0.5, 1.0]))

        for bad in ([-1e-6], [0.5 + 1e-6]):
            with self.assertRaises(ValueError):
                BSC_GRID_SPEC.validate_values(np.array(bad))

        for bad in ([-1e-6], [1.0 + 1e-6]):
            with self.assertRaises(ValueError):
                BEC_GRID_SPEC.validate_values(np.array(bad))

        for spec in (AWGN_GRID_SPEC, BSC_GRID_SPEC, BEC_GRID_SPEC):
            for invalid in (
                np.array([], dtype=float),
                np.array(["0.1"]),
                np.array([True]),
                np.array([np.nan]),
                np.array([np.inf]),
                np.array([-np.inf]),
            ):
                with self.assertRaises(ValueError):
                    spec.validate_values(invalid)

    def test_format_point(self):
        self.assertEqual(AWGN_GRID_SPEC.format_point(-2.5, 3), "SNR -2.500 dB")
        self.assertEqual(AWGN_GRID_SPEC.format_point(0.0, 2), "SNR +0.00 dB")
        self.assertEqual(BSC_GRID_SPEC.format_point(0.03, 4), "tau 0.0300")
        self.assertEqual(BEC_GRID_SPEC.format_point(0.5, 2), "epsilon 0.50")
        self.assertEqual(BSC_GRID_SPEC.format_point(-0.0), "tau 0.000000")
        with self.assertRaises(ValueError):
            BSC_GRID_SPEC.format_point(0.1, -1)


class CreateChannelDescriptorTest(unittest.TestCase):
    def test_supported_channels_and_case_normalization(self):
        awgn = create_channel_descriptor(
            "AWGN", modulation="bpsk", channel_output="soft"
        )
        self.assertIsInstance(awgn, AwgnChannelDescriptor)
        self.assertEqual(awgn.name, "awgn")
        self.assertIs(awgn.grid_spec, AWGN_GRID_SPEC)
        self.assertEqual(awgn.filename_suffix(), "bpsk_soft")
        self.assertEqual(awgn.title_suffix(), "modulation bpsk-soft")

        awgn_default = create_channel_descriptor(
            None, modulation="qpsk", channel_output="hard"
        )
        self.assertIsInstance(awgn_default, AwgnChannelDescriptor)
        self.assertEqual(awgn_default.filename_suffix(), "qpsk_hard")

        bsc = create_channel_descriptor("BSc")
        self.assertIsInstance(bsc, BscChannelDescriptor)
        self.assertEqual(bsc.name, "bsc")
        self.assertEqual(bsc.channel_output, "hard")
        self.assertIs(bsc.grid_spec, BSC_GRID_SPEC)
        self.assertEqual(bsc.filename_suffix(), "bsc")
        self.assertEqual(bsc.title_suffix(), "channel BSC")
        np.testing.assert_allclose(
            bsc.theoretical_in_ber(np.array([0.01, 0.2])), [0.01, 0.2]
        )

        bec = create_channel_descriptor("BEC")
        self.assertIsInstance(bec, BecChannelDescriptor)
        self.assertEqual(bec.name, "bec")
        self.assertEqual(bec.channel_output, "erasure")
        self.assertIs(bec.grid_spec, BEC_GRID_SPEC)
        self.assertEqual(bec.filename_suffix(), "bec")
        self.assertEqual(bec.title_suffix(), "channel BEC")
        np.testing.assert_allclose(
            bec.theoretical_in_ber(np.array([0.1, 0.7])), [0.1, 0.7]
        )
        self.assertEqual(
            create_channel_descriptor("bec", channel_output="hard").channel_output,
            "hard",
        )

    def test_invalid_channel_and_parameters(self):
        with self.assertRaises(ValueError):
            create_channel_descriptor("rayleigh")
        with self.assertRaises(TypeError):
            create_channel_descriptor(123)
        with self.assertRaises(ValueError):
            create_channel_descriptor("awgn", modulation=None, channel_output="soft")
        with self.assertRaises(ValueError):
            create_channel_descriptor("awgn", modulation="bpsk", channel_output="")
        with self.assertRaises(ValueError):
            create_channel_descriptor("awgn", modulation="8psk", channel_output="soft")
        with self.assertRaises(ValueError):
            create_channel_descriptor(
                "awgn", modulation="bpsk", channel_output="erasure"
            )
        with self.assertRaises(ValueError):
            create_channel_descriptor("bsc", channel_output="soft")
        with self.assertRaises(ValueError):
            create_channel_descriptor("bec", channel_output="soft")


class RuntimeChannelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "simulator_awgn_python",
            "channel_impl.so",
        )
        if not os.path.isfile(lib_path):
            chan_compile()

    def test_awgn_channel_soft_hard_received(self):
        n_bits = 2000
        snr_db = 1.5
        tx_bits = np.tile(np.array([0, 1], dtype=np.uint8), n_bits // 2)

        results = {}
        stats = {}
        for output_mode in ("soft", "hard", "received"):
            llr = np.zeros(n_bits, dtype=np.float64)
            channel = create_channel_descriptor(
                "awgn", modulation="bpsk", channel_output=output_mode
            ).instantiate(tx_bits, llr, is_azcw=False)
            in_ber, in_ser = channel.run(snr_db, np.random.default_rng(12345))
            results[output_mode] = llr
            stats[output_mode] = (in_ber, in_ser)

        self.assertEqual(stats["soft"], stats["hard"])
        self.assertEqual(stats["soft"], stats["received"])
        expected_ber = float(Modulation("bpsk").get_ber(snr_db))
        self.assertLess(abs(stats["soft"][0] - expected_ber), 0.02)

        np.testing.assert_array_equal(results["hard"], np.sign(results["soft"]))
        self.assertTrue(np.all(np.isin(results["hard"], [-1.0, 1.0])))

        scale = Modulation("bpsk").sigma_noise(snr_db) ** 2 / 2.0
        np.testing.assert_allclose(results["received"], results["soft"] * scale)

        with self.assertRaises(ValueError):
            AwgnChannel(
                "bpsk",
                "erasure",
                tx_bits,
                np.zeros(n_bits, dtype=np.float64),
                is_azcw=False,
            )

    def test_bsc_channel_azcw_encoded_punctured_and_flip_rate(self):
        # AZCW
        llr_azcw = np.zeros(1000, dtype=np.float32)
        tx_zero = np.zeros(1000, dtype=np.uint8)
        bsc_azcw = BscChannelDescriptor().instantiate(tx_zero, llr_azcw, is_azcw=True)
        in_ber, in_ser = bsc_azcw.run(0.2, np.random.default_rng(11))
        self.assertTrue(np.all(np.isin(llr_azcw, [-1.0, 1.0])))
        self.assertAlmostEqual(in_ber, float(np.mean(llr_azcw == -1.0)))
        self.assertEqual(in_ber, in_ser)

        # Encoded non-zero tx_bits with punctured prefix
        punctured = 20
        total_len = 220
        tx_full = np.zeros(total_len, dtype=np.uint8)
        tx_full[punctured:] = np.tile(np.array([0, 1], dtype=np.uint8), 100)
        llr_full = np.zeros(total_len, dtype=np.float64)
        bsc_enc = BscChannelDescriptor().instantiate(
            tx_full[punctured:], llr_full[punctured:], is_azcw=False
        )
        in_ber_enc, in_ser_enc = bsc_enc.run(0.15, np.random.default_rng(22))
        np.testing.assert_array_equal(llr_full[:punctured], np.zeros(punctured))
        self.assertTrue(np.all(np.isin(llr_full[punctured:], [-1.0, 1.0])))
        expected_flips = np.mean((llr_full[punctured:] < 0) != tx_full[punctured:])
        self.assertAlmostEqual(in_ber_enc, float(expected_flips))
        self.assertEqual(in_ber_enc, in_ser_enc)

        # Statistical flip rate and endpoints
        n_stat = 40000
        llr_stat = np.zeros(n_stat, dtype=np.float64)
        bsc_stat = BscChannel(
            np.zeros(n_stat, dtype=np.uint8), llr_stat, is_azcw=True
        )
        self.assertEqual(bsc_stat.run(0.0, np.random.default_rng(1)), (0.0, 0.0))
        np.testing.assert_array_equal(llr_stat, np.ones(n_stat))

        rate, _ = bsc_stat.run(0.15, np.random.default_rng(33))
        self.assertLess(abs(rate - 0.15), 0.01)

        with self.assertRaises(ValueError):
            bsc_stat.run(-0.01, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            bsc_stat.run(0.51, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            bsc_stat.run(np.nan, np.random.default_rng(1))

    def test_bec_channel_azcw_encoded_punctured_and_erasure_rate(self):
        # AZCW
        llr_azcw = np.zeros(1000, dtype=np.float32)
        tx_zero = np.zeros(1000, dtype=np.uint8)
        bec_azcw = BecChannelDescriptor().instantiate(tx_zero, llr_azcw, is_azcw=True)
        in_ber, in_ser = bec_azcw.run(0.3, np.random.default_rng(44))
        self.assertTrue(np.all(np.isin(llr_azcw, [0.0, 1.0])))
        self.assertAlmostEqual(in_ber, float(np.mean(llr_azcw == 0.0)))
        self.assertEqual(in_ber, in_ser)

        # Encoded non-zero tx_bits with punctured prefix
        punctured = 20
        total_len = 220
        tx_full = np.zeros(total_len, dtype=np.uint8)
        tx_full[punctured:] = np.tile(np.array([0, 1], dtype=np.uint8), 100)
        llr_full = np.zeros(total_len, dtype=np.float64)
        bec_enc = BecChannelDescriptor().instantiate(
            tx_full[punctured:], llr_full[punctured:], is_azcw=False
        )
        in_ber_enc, in_ser_enc = bec_enc.run(0.25, np.random.default_rng(55))
        np.testing.assert_array_equal(llr_full[:punctured], np.zeros(punctured))
        rx_slice = llr_full[punctured:]
        tx_slice = tx_full[punctured:]
        self.assertTrue(np.all(np.isin(rx_slice, [-1.0, 0.0, 1.0])))
        intact = rx_slice != 0.0
        np.testing.assert_array_equal(
            rx_slice[intact], 1.0 - 2.0 * (tx_slice[intact] != 0)
        )
        self.assertAlmostEqual(in_ber_enc, float(np.mean(rx_slice == 0.0)))
        self.assertEqual(in_ber_enc, in_ser_enc)

        # Statistical erasure rate and endpoints
        n_stat = 40000
        llr_stat = np.zeros(n_stat, dtype=np.float64)
        bec_stat = BecChannel(
            np.zeros(n_stat, dtype=np.uint8), llr_stat, is_azcw=True
        )
        self.assertEqual(bec_stat.run(0.0, np.random.default_rng(1)), (0.0, 0.0))
        np.testing.assert_array_equal(llr_stat, np.ones(n_stat))

        self.assertEqual(bec_stat.run(1.0, np.random.default_rng(1)), (1.0, 1.0))
        np.testing.assert_array_equal(llr_stat, np.zeros(n_stat))

        rate, _ = bec_stat.run(0.35, np.random.default_rng(66))
        self.assertLess(abs(rate - 0.35), 0.015)

        with self.assertRaises(ValueError):
            bec_stat.run(-0.01, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            bec_stat.run(1.01, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            bec_stat.run(np.nan, np.random.default_rng(1))

    def test_buffer_validation_errors(self):
        with self.assertRaises(ValueError):
            BscChannel(np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2)), is_azcw=True)
        with self.assertRaises(ValueError):
            BecChannel(np.zeros(4, dtype=np.uint8), np.zeros(5), is_azcw=True)
        with self.assertRaises(ValueError):
            BscChannel(
                np.zeros(4, dtype=np.uint8), np.zeros(4, dtype=np.int32), is_azcw=True
            )


if __name__ == "__main__":
    unittest.main()
