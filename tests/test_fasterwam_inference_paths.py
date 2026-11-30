"""Shared evaluation must preserve Faster-WAM's cached-future model path."""
from types import SimpleNamespace
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from experiments.libero import inference
from experiments.robotwin.policy_config import compose_sim_config, resolve_policy_options
from fasterwam.utils.action_inference import action_inference_method, normalize_action_mode
from experiments.libero.libero_plus_seeding import derive_run_fingerprint
from scripts.run_latency_evaluation import parse_args


@pytest.mark.parametrize('config_name', ['sim_libero', 'sim_libero_plus'])
def test_libero_default_configuration_reaches_cached_base_inference(monkeypatch, config_name):
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base='1.3'):
        cfg = compose(config_name=config_name)
    received = []

    def cached(*, action_infer_mode, **kwargs):
        received.append(action_infer_mode)
        return {'action': torch.zeros(2, 7)}

    model = SimpleNamespace(torch_dtype=torch.float32, infer_action_one_pass_future_cache=cached)
    monkeypatch.setattr(inference, '_obs_to_model_input', lambda *a, **k:
                        (torch.zeros(1, 3, 16, 16), torch.zeros(1, 8), {}))
    monkeypatch.setattr(inference, '_denormalize_action', lambda *a: np.zeros((1, 2, 7)))
    inference._predict_action_chunk({}, 'test task', model, None, cfg,
        action_horizon=2, input_w=16, input_h=16, model_device='cpu')
    assert received == ['base']


@pytest.mark.parametrize('mode', ['base', 'one_pass_future_cache', 'sag_residual', 'sag_coupling'])
def test_libero_uses_cached_future_path_and_passes_ablations(monkeypatch, mode):
    received = {}
    def cached(*, action_infer_mode, num_video_frames, sag_residual_disable_residual_screen,
               sag_residual_disable_euler_correction, **kwargs):
        assert 'compile_action_infer' not in kwargs
        received.update(mode=action_infer_mode, frames=num_video_frames,
                        screen=sag_residual_disable_residual_screen,
                        correction=sag_residual_disable_euler_correction)
        return {'action': torch.zeros(2, 7)}
    def joint(**kwargs):
        raise AssertionError('Joint rollout must not replace future-cache inference')
    model = SimpleNamespace(torch_dtype=torch.float32, infer_action=joint,
                            infer_action_one_pass_future_cache=cached)
    monkeypatch.setattr(inference, '_obs_to_model_input', lambda *a, **k:
                        (torch.zeros(1, 3, 16, 16), torch.zeros(1, 8), {}))
    monkeypatch.setattr(inference, '_denormalize_action', lambda *a: np.zeros((1, 2, 7)))
    cfg = OmegaConf.create(dict(seed=42, data={'train': {'num_frames': 33, 'action_video_freq_ratio': 4}},
        EVALUATION=dict(action_infer_mode=mode, num_inference_steps=10,
                        sag_residual_disable_residual_screen=True,
                        sag_residual_disable_euler_correction=True)))
    inference._predict_action_chunk({}, 'test task', model, None, cfg,
        action_horizon=2, input_w=16, input_h=16, model_device='cpu')
    assert received == dict(mode='base' if mode == 'one_pass_future_cache' else mode,
                            frames=9, screen=True, correction=True)


def test_original_joint_rollout_remains_explicit():
    model = SimpleNamespace(infer_action=lambda: 'joint')
    assert action_inference_method(model, 'joint_rollout')() == 'joint'
    with pytest.raises(ValueError, match='future_cache'):
        action_inference_method(model, 'base')


@pytest.mark.parametrize('benchmark', ['libero', 'libero_plus', 'robotwin'])
@pytest.mark.parametrize('model_name,expected', [
    ('fasterwam', 'base'), ('fastwam', 'joint_rollout'), ('jointwam', 'joint_rollout')])
def test_default_inference_follows_the_selected_upstream_task(benchmark, model_name, expected):
    root = Path(__file__).resolve().parents[1]
    task = (f'robotwin_{model_name}_3cam_384_1e-4' if benchmark == 'robotwin'
            else f'libero_{model_name}_2cam224_1e-4')
    with initialize_config_dir(config_dir=str(root / 'configs'), version_base='1.3'):
        cfg = compose(config_name='sim_' + benchmark, overrides=['task=' + task])
    model = SimpleNamespace(infer_action=lambda: 'joint_rollout',
                            infer_action_one_pass_future_cache=lambda: 'base')
    assert normalize_action_mode(cfg.EVALUATION.action_infer_mode) == expected
    assert action_inference_method(model, cfg.EVALUATION.action_infer_mode)() == expected
    if benchmark == 'libero_plus':
        # The result fingerprint must resolve the restored task interpolation.
        default_fingerprint = derive_run_fingerprint(cfg)
        cfg.EVALUATION.action_infer_mode = 'sag_residual'
        assert derive_run_fingerprint(cfg) != default_fingerprint


def test_robotwin_keeps_28_steps_and_resolves_ablation_overrides():
    cfg = compose_sim_config(None, None, None)
    defaults = resolve_policy_options({}, cfg)
    assert defaults['replan_steps'] == 28 and defaults['action_horizon'] == 32
    assert defaults['sag_residual_window_size'] == 8
    assert defaults['sag_coupling_lambda_last_step'] == 0.01
    options = resolve_policy_options({'sag_residual_disable_residual_screen': 'true',
                                      'sag_residual_disable_euler_correction': 'true'}, cfg)
    assert options['sag_residual_disable_residual_screen']
    assert options['sag_residual_disable_euler_correction']


@pytest.mark.parametrize('benchmark,checkpoint', [
    ('libero', 'libero/step_021700.pt'), ('libero-plus', 'libero/step_021700.pt'),
    ('robotwin', 'robotwin/step_029355.pt')])
def test_latency_defaults_use_official_fasterwam_checkpoints(benchmark, checkpoint):
    args = parse_args(['run', '--benchmark', benchmark])
    assert args.checkpoint.as_posix().endswith('checkpoints/fasterwam_release/' + checkpoint)
    assert args.dataset_stats == args.checkpoint.with_name('dataset_stats.json')
