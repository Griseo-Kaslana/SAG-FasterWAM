from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from omegaconf import OmegaConf

from experiments.robotwin.fasterwam_policy import deploy_policy


def test_robotwin_policy_passes_final_step_lambda_to_model():
    received = {}

    def infer_action(*, sag_coupling_lambda_last_step=None, **kwargs):
        received["sag_coupling_lambda_last_step"] = sag_coupling_lambda_last_step
        return {"action": torch.zeros(2, 1)}

    model = SimpleNamespace(
        load_checkpoint=Mock(),
        to=Mock(),
        eval=Mock(),
        infer_action_one_pass_future_cache=infer_action,
    )
    model.to.return_value = model
    model.eval.return_value = model
    processor = SimpleNamespace(
        eval=Mock(),
        set_normalizer_from_stats=Mock(),
    )
    processor.eval.return_value = processor

    with (
        patch.object(deploy_policy, "instantiate", side_effect=[model, processor]),
        patch.object(deploy_policy, "load_dataset_stats_from_json", return_value={}),
    ):
        policy = deploy_policy.WorldActionRobotWinPolicy(
            model_cfg=OmegaConf.create({}),
            processor_cfg=OmegaConf.create({}),
            checkpoint_path="unused.pt",
            dataset_stats_path="unused.json",
            device="cpu",
            model_dtype=torch.float32,
            action_horizon=2,
            replan_steps=1,
            num_inference_steps=5,
            sigma_shift=None,
            seed=42,
            text_cfg_scale=1.0,
            negative_prompt="",
            rand_device="cpu",
            tiled=False,
            timing_enabled=False,
            num_video_frames=1,
            action_infer_mode="sag_coupling",
            sag_coupling_lambda_last_step=0.01,
        )
    policy._build_robotwin_image_tensor = Mock(return_value=torch.zeros(1, 3, 16, 16))
    policy._normalize_state = Mock(return_value=torch.zeros(1))
    policy._denormalize_action = Mock(return_value=np.zeros((1, 2, 1)))

    policy._infer_action_chunk({"joint_action": {"vector": [0.0]}}, "task")

    assert received["sag_coupling_lambda_last_step"] == 0.01
