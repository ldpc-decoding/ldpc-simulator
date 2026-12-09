"""
Simulation settings description and JSON loader tools
"""

# This file is part of the simulator_awgn_python distribution
# https://github.com/and-kirill/simulator_awgn_python/.
# Copyright (c) 2023 Kirill Andreev.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

import copy
import multiprocessing
import sys
import os
import dataclasses
import socket
import itertools
import numpy as np
from rich import print

from channels import (
    AWGN_GRID_SPEC,
    BEC_GRID_SPEC,
    BSC_GRID_SPEC,
    ChannelDescriptor,
    ChannelGridSpec,
)
from .tools import read_array, dir_exists, load_json, load_settings


HLINE_STR = '------------------------------------------------------------------------'


@dataclasses.dataclass
class SimulationSettings:
    """
    Simulation settings required by the simulator
    """
    # MATLAB-like channel parameter range string like '0:0.1:10'
    param_range: object
    # Simulator keeps a unique set of grid points.
    # To avoid floating numbers comparison, specify the parameter precision
    param_precision: int

    # Each grid point is simulated until (point stop criterion):
    #  - Maximum number of errors has been reached
    #  - Maximum number of experiments has been reached
    max_errors: float  # Considered as float (may need for multiple access channel simulations)
    max_experiments: int  # The number of tests for each point will not exceed this value

    # Simulation is performed batch-by-batch, each batch is evaluated using a multiprocessing pool.
    # Each batch consists of tasks with the same parameter value.
    # The batch size is selected in accordance with 'errors_per_batch' parameter:
    #  - batch size equals to 'errors_per_batch' divided by probability of error @grid point
    #  - batch size from the previous point is used if there is no statistics for this point
    # Total number of simultaneously scheduled batches equals to "look_ahead" parameter.
    # It is recommended to set look_ahead > 1 for better CPU load.
    #
    # NOTE: 1. Next task can start immediately after any worker in the pool has completed
    #          the previous task.
    #       2. 'look_ahead' is simultaneously the number of points to be simulated and the number
    #          of simultaneously scheduled batches.
    # Each time simulator schedules a batch for the grid value from the scheduling list that has a
    # minimum number of errors. The last point in the scheduling list is set as follows:
    #  - Find the last point with error probability above 'min_error_prob' among all points
    #    having positive number of collected errors.
    #  - Include next 'look_ahead' points in the scheduled list.
    # Simulator will schedule all points starting from the noisiest point in the range.
    # Simulation terminates when the point stop criterion holds for all points
    # from the scheduling list.
    min_error_prob: float  # Minimum probability of error to be evaluated
    grid_spec: ChannelGridSpec = AWGN_GRID_SPEC
    look_ahead: int = 2  # Num. of points simulated after the 'min_error_prob' reached
    # Given the above scheduling strategy, 'errors_per_batch' makes a trade-off between how fast
    # the simulator will evaluate new points and how much statistics will be collected
    # before the simulator will include the next point in the scheduling list
    errors_per_batch: float = 10
    # To reduce inter-process communication overhead, each task may consist of several
    # decoding attempts. Use this parameter to set this number of attempts.
    chunk_size: int = 1
    # Maximum batch size. Avoid extremely large batches to reduce memory consumption of
    # master process
    max_batch_size: int = int(1e6)
    # Specify the number of workers manually. For long codes, smaller number of workers may
    # result in higher simulated bit-rate due to CPU cache issues
    n_workers: int = multiprocessing.cpu_count()
    # Logging file. Note that crash events will be logged here.
    log_file: str = 'log_simulator.log'

    # Bitrate printing functionality
    bitrate_smooth_time: float = 120.0
    bitrate_print_period: float = 1.0

    def __init__(
        self,
        param_range=None,
        param_precision=None,
        max_errors=None,
        max_experiments=None,
        min_error_prob=None,
        look_ahead: int = 2,
        errors_per_batch: float = 10,
        chunk_size: int = 1,
        max_batch_size: int = int(1e6),
        n_workers: int = multiprocessing.cpu_count(),
        log_file: str = 'log_simulator.log',
        bitrate_smooth_time: float = 120.0,
        bitrate_print_period: float = 1.0,
        *,
        grid_spec: ChannelGridSpec = AWGN_GRID_SPEC,
        snr_range=None,
        snr_precision=None,
    ):
        if grid_spec is None:
            grid_spec = AWGN_GRID_SPEC
        if not isinstance(grid_spec, ChannelGridSpec):
            raise TypeError(
                f'grid_spec must be a ChannelGridSpec, got {type(grid_spec).__name__}'
            )
        if param_range is not None and snr_range is not None:
            raise ValueError("Specify either 'param_range' or 'snr_range', not both")
        effective_range = param_range if param_range is not None else snr_range
        if effective_range is None:
            raise TypeError(
                "SimulationSettings.__init__() missing required argument: "
                "'param_range' (or 'snr_range')"
            )
        if param_precision is not None and snr_precision is not None:
            raise ValueError("Specify either 'param_precision' or 'snr_precision', not both")
        effective_precision = param_precision if param_precision is not None else snr_precision
        if effective_precision is None:
            effective_precision = grid_spec.default_precision

        missing = [
            name for name, val in (
                ('max_errors', max_errors),
                ('max_experiments', max_experiments),
                ('min_error_prob', min_error_prob),
            )
            if val is None
        ]
        if missing:
            raise TypeError(
                f"SimulationSettings.__init__() missing required argument(s): {', '.join(missing)}"
            )

        self.param_range = effective_range
        self.param_precision = effective_precision
        self.max_errors = max_errors
        self.max_experiments = max_experiments
        self.min_error_prob = min_error_prob
        self.grid_spec = grid_spec
        self.look_ahead = look_ahead
        self.errors_per_batch = errors_per_batch
        self.chunk_size = chunk_size
        self.max_batch_size = max_batch_size
        self.n_workers = n_workers
        self.log_file = log_file
        self.bitrate_smooth_time = bitrate_smooth_time
        self.bitrate_print_period = bitrate_print_period
        self.__post_init__()

    @property
    def snr_range(self):
        """Backward-compatible alias for param_range."""
        return self.param_range

    @property
    def snr_array(self):
        """Backward-compatible alias for param_array."""
        return self.param_array

    @property
    def snr_precision(self):
        """Backward-compatible alias for param_precision."""
        return self.param_precision

    def get_batch_size(self, p_error, n_experiments):
        """
        Get batch size in accordance with the probability of error and
        the number of conducted experiments.
        """
        n_tests = self.errors_per_batch / p_error
        n_remaining = max(self.max_experiments + 1 - n_experiments, 0)
        n_remaining = min(n_tests, n_remaining)
        return int(np.ceil(n_remaining / self.chunk_size))

    def __post_init__(self):
        """
        Perform sanity checks
        """
        if (
            isinstance(self.param_precision, bool)
            or not isinstance(self.param_precision, (int, np.integer))
        ):
            raise ValueError(f'Invalid value for parameter precision: {self.param_precision}')
        self.param_precision = int(self.param_precision)
        if self.param_precision < 0 or self.param_precision > 15:
            raise ValueError(f'Invalid value for SNR precision: {self.param_precision}')
        raw_range = read_array(self.param_range)
        if raw_range is None:
            raise ValueError(f'{self.grid_spec.param_name} range must not be empty')
        self.grid_spec.validate_values(raw_range)
        # Sort and merge grid points close to each other and order highest noise first
        unique_vals = np.unique(np.round(raw_range.astype(float), self.param_precision))
        if len(raw_range) != len(unique_vals):
            raise ValueError(f'{self.grid_spec.param_name.upper()} step is below precision.')
        self.param_array = self.grid_spec.sort_for_scheduler(unique_vals)
        if self.chunk_size < 1:
            raise ValueError('Chunk size must be a positive integer')
        if self.max_errors < 0:
            raise ValueError('Maximum number of errors must be a positive number')
        if self.min_error_prob <= 0 or self.min_error_prob >= 1:
            raise ValueError('Minimum probability threshold must be in (0, 1) interval')
        if self.look_ahead < 1:
            raise ValueError('Look ahead be a positive integer')
        dir_exists(self.log_file)

    def __str__(self):
        """
        Printing function for visual check
        """
        if self.grid_spec.param_name == 'snr':
            param_label = 'SNR'
            range_suffix = ' dB'
        else:
            param_label = self.grid_spec.param_name.upper()
            range_suffix = ''

        msg = f'{param_label} range:'.ljust(31)
        msg += f'{self.param_range}{range_suffix} (total {len(self.param_array)} points)\n'
        msg += f'{param_label} precision:'.ljust(31)
        msg += f'{self.param_precision} digits to distinguish unique points\n'
        msg += f'MAX number of errors:          {self.max_errors:1.4e}\n'
        msg += f'MAX number of experiments:     {self.max_experiments:1.4e}\n'
        msg += f'MIN probability of error:      {self.min_error_prob:1.4e}\n'
        msg += f'Scheduler \'look ahead\':        {self.look_ahead} {param_label} points\n'
        msg += f'Target num. of errors / batch: {self.errors_per_batch:1.3f}\n'
        msg += f'Chunk size:                    {self.chunk_size}\n'
        msg += f'Maximum batch size:            {self.max_batch_size}\n'
        msg += f'The number of workers:         {self.n_workers}\n'
        msg += f'Simulation log file:          \'{self.log_file}\''
        return msg


@dataclasses.dataclass
class PostprocessingSettings:
    """
    Postprocessing parameters like confidence intervals, maximum regression degree, etc
    """
    # Confidence level for error bars
    confidence_level: float = 0.95
    # Bernoulli's regression parameters
    # Ignore points above this probability of error
    # Starting from the lowest SNR, find the last point with probability of error
    # above this threshold and ignore all previous data
    pe_threshold: float = 0.95
    # Maximum regression degree
    max_degree: float = 15
    # Maximum degree should not exceed a fixed portion of points collected
    max_degree_ratio: float = 3
    # Regression type: 'polynomial' or 'spline'.
    # The second option may be preferable in the case of error-floor
    regression_type: str = 'polynomial'

    def __str__(self):
        """
        Printing function for visual check
        """
        msg = f'Confidence level for FER error bars:               {self.confidence_level:1.4f}\n'
        msg += f'Error probability upper threshold (Bernoulli fit): {self.pe_threshold:1.4f}\n'
        msg += 'Maximum regression degree:                         '
        msg += f'MIN({self.max_degree}, #points / {self.max_degree_ratio})\n'
        msg += f'Regression type (\'spline\' or \'polynomial\'):       \'{self.regression_type}\''
        return msg

    def __post_init__(self):
        if self.confidence_level <= 0 or self.confidence_level >= 1:
            raise ValueError('Confidence level must be in (0, 1) interval')
        if self.pe_threshold <= 0 or self.pe_threshold >= 1:
            raise ValueError('Error probability threshold must be in (0, 1) interval')
        if self.regression_type not in ['polynomial', 'spline']:
            raise ValueError(f'Illegal value of regression type: {self.regression_type}')


@dataclasses.dataclass
class VisualizationSettings:
    """
    Plot server settings
    """
    # IP address
    ip_address: str = '127.0.0.1'
    # Starting port number. For multiple experiments, port will be allocated incrementally
    start_port: int = 8888
    # Live plot update period (ms)
    update_ms: int = 5000
    # Plot Server's stdout will be redirected to the following file:
    log_file: str = 'log_plotserver.log'

    def __post_init__(self):
        """
        Sanity checks
        """
        if self.start_port <= 0 or self.start_port > 65536:
            raise ValueError('Port number must be a positive integer below 65536')
        if self.update_ms <= 0:
            raise ValueError('Update period must be a positive integer')
        try:
            socket.inet_aton(self.ip_address)
            # legal
        except socket.error as exc:
            raise ValueError(f'Invalid IP address: {self.ip_address}') from exc
        self.url = self.get_url()
        dir_exists(self.log_file)

    def increment_port(self):
        """
        Increment port for the next experiment
        """
        self.start_port += 1
        self.url = self.get_url()

    def get_url(self):
        """
        Get URL to be printed
        """
        return f'http://{self.ip_address}:{self.start_port}'

    def __str__(self):
        msg = f'Plot server URL: {self.url} updated each {self.update_ms / 1e3:1.3f} seconds.\n'
        msg += f'Logfile:        \'{self.log_file}\''
        return msg


_ALL_GRID_SPECS = (AWGN_GRID_SPEC, BSC_GRID_SPEC, BEC_GRID_SPEC)
_ALL_RANGE_KEYS = {key for spec in _ALL_GRID_SPECS for key in spec.range_keys}
_ALL_PRECISION_KEYS = {key for spec in _ALL_GRID_SPECS for key in spec.precision_keys}


def _normalize_simulation_dict(sim_config, grid_spec):
    """Validate and normalize channel-specific simulation range and precision keys."""
    if not isinstance(sim_config, dict):
        raise ValueError('Simulation section must be a JSON object')
    sim_dict = dict(sim_config)

    allowed_range_keys = set(grid_spec.range_keys)
    allowed_precision_keys = set(grid_spec.precision_keys)

    unexpected_range = sorted((set(sim_dict) & _ALL_RANGE_KEYS) - allowed_range_keys)
    if unexpected_range:
        raise ValueError(
            f"Range key(s) {unexpected_range} are invalid for channel parameter "
            f"'{grid_spec.param_name}' (expected one of {grid_spec.range_keys})"
        )
    unexpected_precision = sorted(
        (set(sim_dict) & _ALL_PRECISION_KEYS) - allowed_precision_keys
    )
    if unexpected_precision:
        raise ValueError(
            f"Precision key(s) {unexpected_precision} are invalid for channel parameter "
            f"'{grid_spec.param_name}' (expected one of {grid_spec.precision_keys})"
        )

    found_range_keys = [key for key in grid_spec.range_keys if key in sim_dict]
    if not found_range_keys:
        raise ValueError(
            f"Simulation config must specify one of {grid_spec.range_keys} "
            f"for channel parameter '{grid_spec.param_name}'"
        )
    if len(found_range_keys) > 1:
        raise ValueError(
            f"Conflicting range keys {found_range_keys} in simulation config"
        )
    param_range = sim_dict.pop(found_range_keys[0])

    found_precision_keys = [key for key in grid_spec.precision_keys if key in sim_dict]
    if len(found_precision_keys) > 1:
        raise ValueError(
            f"Conflicting precision keys {found_precision_keys} in simulation config"
        )
    if found_precision_keys:
        param_precision = sim_dict.pop(found_precision_keys[0])
        if param_precision is None:
            raise ValueError(
                f"Precision key '{found_precision_keys[0]}' must not be null"
            )
    else:
        param_precision = grid_spec.default_precision

    if 'grid_spec' in sim_dict:
        raise ValueError("Simulation config must not override 'grid_spec'")

    sim_dict['param_range'] = param_range
    sim_dict['param_precision'] = param_precision
    sim_dict['grid_spec'] = grid_spec
    return sim_dict


class Settings:
    """
    Aggregated settings
    """
    def __init__(self, filename, config_type):
        data = load_json(filename)
        # Config sections that contain non-default parameters
        required_sections = ['simulation', 'experiment']
        if not all(item in data for item in required_sections):
            msg = ''.join([f'{item} ' for item in required_sections])
            print(f'JSON does not contain one of {msg} sections')
            sys.exit(1)

        exp_section = data.get('experiment')
        if not isinstance(exp_section, dict):
            print('Illegal experiment config: experiment section must be a JSON object')
            sys.exit(1)

        top_channel = data.get('channel')
        if 'channel' in data and (not isinstance(top_channel, str) or not top_channel.strip()):
            print('Illegal experiment config: top-level channel must be a non-empty string')
            sys.exit(1)

        experiment_list = expand_experiment_parameters(exp_section)
        for config in experiment_list:
            if top_channel is not None:
                exp_channel = config.get('channel')
                if exp_channel is not None:
                    if (
                        not isinstance(exp_channel, str)
                        or exp_channel.strip().lower() != top_channel.strip().lower()
                    ):
                        print(
                            f"Illegal experiment config: channel {exp_channel!r} "
                            f"conflicts with top-level channel {top_channel!r}"
                        )
                        sys.exit(1)
                config['channel'] = top_channel
            else:
                config.setdefault('channel', 'awgn')

        self.__all_experiments = [load_settings(config_type, config) for config in experiment_list]
        try:
            [check_experiment_config(experiment) for experiment in self.__all_experiments]
            param_names = {
                exp.channel_desc.grid_spec.param_name for exp in self.__all_experiments
            }
            if len(param_names) != 1:
                raise ValueError(
                    'All experiments in one config must share the same channel parameter'
                )
        except ValueError as exc:
            print('Illegal experiment config:', exc)
            sys.exit(1)

        grid_spec = self.__all_experiments[0].channel_desc.grid_spec
        try:
            sim_dict = _normalize_simulation_dict(data.get('simulation'), grid_spec)
        except ValueError as exc:
            print('Illegal simulation config:', exc)
            sys.exit(1)

        self.simulation = load_settings(SimulationSettings, sim_dict)
        self.postproc = load_settings(PostprocessingSettings, data.get('postprocessing', {}))
        self.__visualization = load_settings(VisualizationSettings, data.get('visualization', {}))

    def __str__(self):
        msg = '------------------------ Simulation parameters: ------------------------\n'
        msg += self.simulation.__str__()
        msg += '\n---------------------- Postprocessing parameters: ----------------------\n'
        msg += self.postproc.__str__()
        msg += '\n' + HLINE_STR + '\n'
        msg += f'Simulation plan contains {len(self.__all_experiments)} experiment(s).\n'
        msg += HLINE_STR
        return msg

    def next_experiment(self, print_exp=True, print_vis=True):
        """
        Get the next experiment from the experiment plan
        :param print_exp print experiment parameters
        :param print_vis print visualization parameters
        """
        if not self.__all_experiments:
            return None, None
        exp_settings = self.__all_experiments.pop(0)
        vis_settings = dataclasses.replace(self.__visualization)
        self.__visualization.increment_port()
        if print_exp:
            msg = '------------------------- Current experiment: --------------------------\n'
            msg += str(exp_settings)
            msg += '\n' + HLINE_STR
            if print_vis:
                msg += '\n'
                msg += str(vis_settings)
                msg += '\n' + HLINE_STR
            print(msg)
        return vis_settings, exp_settings

    def remaining(self):
        """
        Get the number of remaining experiments
        """
        return len(self.__all_experiments)


def check_experiment_config(config):
    """
    Check that experiment configuration has all required parameters:
     - title:          a string to be presented as a title of live-plot
     - filename:       a path to file where the simulated data should be saved
     - channel_desc:   ChannelDescriptor (required by simulator and postprocessing)
     - inf_bits_count: to print simulated information bit-rate
    """
    required_parameters = ['filename', 'title', 'channel_desc', 'inf_bits_count']
    for param in required_parameters:
        if not hasattr(config, param):
            raise ValueError(f'Experiment config must have {param} attribute')
    if not isinstance(config.channel_desc, ChannelDescriptor):
        raise ValueError('Experiment config channel_desc must be a ChannelDescriptor')
    # Check that filename has a proper extension
    # when writing a text file, this extension will be replaced with *.txt
    if len(os.path.splitext(config.filename)) <= 1:
        raise ValueError('Output files without extension are not supported')
    if os.path.splitext(config.filename)[-1] != '.pickle':
        raise ValueError('Output files must have *.pickle extension')


def expand_experiment_parameters(exp_params: dict):
    """
    If any parameter is a list, then run experiments iterating through this list
    If there are multiple list in parameters, the experiment setup is a product of this lists
    Total number of experiments will be a product of all lengths
    :param exp_params Experiment parameters
    """
    iterate_through = {}
    for param, value in exp_params.items():
        if isinstance(value, list):
            iterate_through[param] = value
    if not iterate_through:
        return [copy.deepcopy(exp_params)]

    all_experiments = []
    param_names = list(iterate_through.keys())
    for param_tuple in itertools.product(*iterate_through.values()):
        expanded = copy.deepcopy(exp_params)
        for param, value in zip(param_names, param_tuple):
            expanded[param] = value
        all_experiments.append(expanded)
    return all_experiments
