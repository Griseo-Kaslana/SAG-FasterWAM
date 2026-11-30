"""Select the upstream Faster-WAM action path without changing its model API."""


def normalize_action_mode(mode):
    mode = str(mode).strip().lower()
    return "base" if mode == "one_pass_future_cache" else mode


def action_inference_method(model, mode):
    if normalize_action_mode(mode) == "joint_rollout":
        return model.infer_action
    method = getattr(model, "infer_action_one_pass_future_cache", None)
    if not callable(method):
        raise ValueError("Faster-WAM evaluation requires infer_action_one_pass_future_cache().")
    return method
