"""
Main function
"""
import json
import os
# Numpy is required for single_run function only
import numpy as np

from lbc_encoder.lbc_encoder import lib_compile as lbc_compile
from ldpc_soft_py.bin_ldpc_soft import lib_compile as ldpc_compile
from ldpc_py.cpp_bin_ldpc_gdms import lib_compile as gdms_compile
from ldpc_py.cpp_bin_ldpc_egdbf import lib_compile as egdbf_compile
from ldpc_py.cpp_bin_ldpc_gf import lib_compile as gf_compile
from simulator_awgn_python.channel import lib_compile as chan_compile
from ldpc_experiment import LdpcExperimentInstance, LdpcExperimentSettings, LdpcDataEntry
from simulator_awgn_python.tools import load_json

def compile_all():
    """
    Compile all libraries involved
    """
    chan_compile()
    ldpc_compile()  # LDPC codec
    gdms_compile()  # C++ gradient-descent min-sum decoder
    egdbf_compile()  # C++ edge-wise gradient descent bit-flipping decoder
    gf_compile()  # C++ gradient flow decoder
    lbc_compile()  # Low-complexity encoder


def _codec_needs_cpp(codec_cfg):
    if not isinstance(codec_cfg, dict):
        return False
    codec_type = str(codec_cfg.get('type', '')).lower()
    algorithm = str(codec_cfg.get('algorithm', '')).lower()
    if 'soft' in codec_type or 'cpp' in algorithm:
        return True
    src_dir = codec_cfg.get('src_dir')
    code_file = codec_cfg.get('code')
    if isinstance(src_dir, str) and isinstance(code_file, str):
        code_path = os.path.join(src_dir, code_file)
        if os.path.isfile(code_path):
            try:
                with open(code_path, 'r', encoding='utf-8') as fdesc:
                    code_cfg = json.load(fdesc)
                if isinstance(code_cfg, dict) and code_cfg.get('generator') is not None:
                    return True
            except (OSError, json.JSONDecodeError):
                return False
    return False


def _needs_cpp_compile(config):
    """Return True if the experiment configuration requires C++ shared libraries."""
    if not isinstance(config, dict):
        return False
    experiment = config.get('experiment')
    if not isinstance(experiment, dict):
        return False

    channel = config.get('channel')
    if channel is None:
        exp_channel = experiment.get('channel', 'awgn')
        channels = exp_channel if isinstance(exp_channel, list) else [exp_channel]
    else:
        channels = [channel]

    if any(isinstance(ch, str) and ch.strip().lower() == 'awgn' for ch in channels):
        return True

    codecs = experiment.get('codec')
    codec_list = codecs if isinstance(codecs, list) else [codecs]
    return any(_codec_needs_cpp(codec_cfg) for codec_cfg in codec_list)


def single_run(config_filename='experiment.json', channel_param=-8.0, *, snr_db=None):
    """
    This function instantiates the experiment and performs a single test.
    When creating a new experiment, check that this run is succesful
    """
    # Works only with single experiment (do not specify lists of parameters)
    config = load_json(config_filename)
    exp_cfg = dict(config['experiment'])
    if 'channel' in config:
        exp_channel = exp_cfg.get('channel')
        if exp_channel is not None and exp_channel != config['channel']:
            raise ValueError(
                f"Experiment channel {exp_channel!r} conflicts with top-level channel "
                f"{config['channel']!r}"
            )
        exp_cfg['channel'] = config['channel']
    else:
        exp_cfg.setdefault('channel', 'awgn')
    # Create experiment settings
    exp_settings = LdpcExperimentSettings(**exp_cfg)
    # Create experiment instance
    exp_instance = LdpcExperimentInstance(exp_settings)
    # Perform single run and print the output
    param = channel_param if snr_db is None else snr_db
    data = exp_instance.run(param, np.random.default_rng(seed=1))
    print(data)


def main():
    from simulator_awgn_python.simulator import cmdline_argparser, run_all_experiments

    args = cmdline_argparser()
    config = load_json(args.config)
    if _needs_cpp_compile(config):
        compile_all()
    run_all_experiments(LdpcExperimentSettings, LdpcExperimentInstance, LdpcDataEntry, args=args)


if __name__ == '__main__':
    main()
