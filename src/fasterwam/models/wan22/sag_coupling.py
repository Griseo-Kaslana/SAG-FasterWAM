"""Random Euler--Maruyama target chain used by SAG-Coupling.

This module contains no FastWAM-specific visual or Action DiT code.  Callers
provide the target velocity predictor, leaving the random target chain small
enough to test independently before speculative sampling is introduced.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

import torch

from fasterwam.utils.sag_coupling_timing import SAGCouplingExecutionTiming


TargetVelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_TIMESTEP_SCALE = 1000.0
_DRAFT_MODES = frozenset(("frozen_velocity", "frozen_clean_action"))


def _cpu_span(
    execution_timing: SAGCouplingExecutionTiming | None,
    name: str,
) -> ContextManager[None]:
    return nullcontext() if execution_timing is None else execution_timing.cpu_span(name)


def _cuda_span(
    execution_timing: SAGCouplingExecutionTiming | None,
    name: str,
    *,
    batch_size: int | None = None,
) -> ContextManager[None]:
    return (
        nullcontext()
        if execution_timing is None
        else execution_timing.cuda_span(name, batch_size=batch_size)
    )


def _validate_inputs(
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    noise_strength: float,
) -> None:
    if initial_state.ndim < 1 or initial_state.shape[0] != 1:
        raise ValueError(
            "`initial_state` must have a leading batch dimension of one, "
            f"got shape {tuple(initial_state.shape)}"
        )
    if timesteps.ndim != 1 or deltas.ndim != 1:
        raise ValueError(
            f"`timesteps` and `deltas` must be 1D, got {tuple(timesteps.shape)} and {tuple(deltas.shape)}"
        )
    if timesteps.shape != deltas.shape:
        raise ValueError(
            f"`timesteps` and `deltas` must have the same length, got {timesteps.shape[0]} and {deltas.shape[0]}"
        )
    if timesteps.numel() == 0:
        raise ValueError("At least one inference step is required.")
    if not torch.isfinite(timesteps).all() or not torch.isfinite(deltas).all():
        raise ValueError("`timesteps` and `deltas` must contain only finite values.")
    if not bool((timesteps > 0).all()):
        raise ValueError("SAG-Coupling requires strictly positive inference timesteps.")
    if not bool((deltas < 0).all()):
        raise ValueError("SAG-Coupling requires strictly negative inference deltas.")
    strength = float(noise_strength)
    if not math.isfinite(strength) or strength < 0:
        raise ValueError(f"`noise_strength` must be finite and non-negative, got {noise_strength}")


def _target_velocity(
    target_predictor: TargetVelocityFn,
    state: torch.Tensor,
    timestep: torch.Tensor,
    stats: dict,
    execution_timing: SAGCouplingExecutionTiming | None = None,
) -> torch.Tensor:
    velocity = target_predictor(state, timestep)
    with _cuda_span(execution_timing, "target_velocity_validation"):
        if not isinstance(velocity, torch.Tensor) or velocity.shape != state.shape:
            got_shape = None if not isinstance(velocity, torch.Tensor) else tuple(velocity.shape)
            raise ValueError(
                "`target_predictor` must return a tensor with the same shape as its state input, "
                f"got {got_shape} for input {tuple(state.shape)}"
            )
        if not torch.isfinite(velocity).all():
            raise ValueError("`target_predictor` returned non-finite velocities.")
    stats["target_calls"] += 1
    stats["target_steps"] += int(state.shape[0])
    stats["target_batch_sizes"].append(int(state.shape[0]))
    return velocity


def _draw_noise(
    reference: torch.Tensor,
    generator: Optional[torch.Generator],
    execution_timing: SAGCouplingExecutionTiming | None = None,
) -> torch.Tensor:
    noise_device = reference.device if generator is None else torch.device(generator.device)
    if noise_device.type == "cpu":
        with _cpu_span(execution_timing, "process_noise_cpu"):
            noise = torch.randn(
                reference.shape,
                generator=generator,
                device=noise_device,
                dtype=torch.float32,
            )
    else:
        with _cuda_span(execution_timing, "process_noise_gpu"):
            noise = torch.randn(
                reference.shape,
                generator=generator,
                device=noise_device,
                dtype=torch.float32,
            )
    if noise.device.type == "cpu" and reference.device.type == "cuda":
        with _cuda_span(execution_timing, "process_noise_cpu_to_gpu"):
            return noise.to(device=reference.device, dtype=reference.dtype)
    return noise.to(device=reference.device, dtype=reference.dtype)


def _initialize_state(
    initial_state: torch.Tensor,
    state_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """Select SAG-Coupling state-update arithmetic for the requested precision."""
    if state_dtype is None:
        return initial_state
    if state_dtype != torch.float32:
        raise ValueError(
            "`state_dtype` must be None for native precision or torch.float32 for FP32 precision, "
            f"got {state_dtype}."
        )
    return initial_state.to(dtype=torch.float32)


def sag_coupling_serial_sample(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: TargetVelocityFn,
    noise_strength: float,
    noise_generator: Optional[torch.Generator] = None,
    state_dtype: Optional[torch.dtype] = None,
    execution_timing: SAGCouplingExecutionTiming | None = None,
    noise_strength_schedule: Optional[list] = None,
) -> tuple[torch.Tensor, dict]:
    """Sample the SAG-Coupling target chain without speculative acceleration.

    The FastWAM scheduler supplies model timesteps in ``[0, 1000]`` and
    normalized negative deltas.  For each step this function samples

    ``x_next = x + delta * (a * v_theta + lambda^2 * x / 2) + sigma * z``,

    where ``a = 1 + lambda^2 * (1 - timestep / 1000) / 2`` and
    ``sigma = lambda * sqrt(-delta * timestep / 1000)``.  At
    ``lambda=0`` the update intentionally reduces to FastWAM's Base Euler
    update without drawing any random noise.

    """
    _validate_inputs(initial_state, timesteps, deltas, noise_strength)

    lam_schedule = None
    if noise_strength_schedule is not None:
        lam_schedule = [float(x) for x in noise_strength_schedule]
        if len(lam_schedule) != deltas.numel():
            raise ValueError(
                f"`noise_strength_schedule` must have one value per step "
                f"({deltas.numel()}), got {len(lam_schedule)}."
            )

    state = _initialize_state(initial_state, state_dtype)
    lambda_squared = float(noise_strength) ** 2
    stats = {
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "noise_scales": [],
        "state_dtype": str(state.dtype),
        "lambda_schedule": lam_schedule,
    }

    for step_idx, (timestep, delta) in enumerate(zip(timesteps, deltas)):
        step_timestep = timestep.reshape(1).to(device=state.device, dtype=state.dtype)
        step_delta = delta.to(device=state.device, dtype=state.dtype)
        if lam_schedule is not None:
            lambda_squared = lam_schedule[step_idx] ** 2
        velocity = _target_velocity(
            target_predictor,
            state,
            step_timestep,
            stats,
            execution_timing,
        )

        if state_dtype is not None:
            # Action DiT may produce BF16 velocities, but every SAG-Coupling
            # transition quantity is FP32 on the reference path.
            with _cuda_span(execution_timing, "target_velocity_conversion"):
                velocity = velocity.to(dtype=state.dtype)

        if lambda_squared == 0.0:
            # Preserve the Base Euler arithmetic exactly for the zero-noise limit.
            with _cuda_span(execution_timing, "target_state_update"):
                state = state + velocity * step_delta
            stats["noise_scales"].append(0.0)
            continue

        with _cuda_span(execution_timing, "target_state_update"):
            tau = step_timestep / _TIMESTEP_SCALE
            coefficient = 1.0 + 0.5 * lambda_squared * (1.0 - tau)
            coefficient = coefficient.view(-1, *([1] * (state.ndim - 1)))
            state_scale = 0.5 * lambda_squared
            sigma_scale = torch.sqrt((-step_delta * tau) * lambda_squared)
            sigma = sigma_scale.view(-1, *([1] * (state.ndim - 1)))
            drift = coefficient * velocity
            drift = drift + state_scale * state
            mean = state + drift * step_delta
        noise = _draw_noise(state, noise_generator, execution_timing)
        with _cuda_span(execution_timing, "target_state_update"):
            state = mean + sigma * noise
        stats["noise_scales"].append(float(sigma.detach().float().mean().item()))

    return state, stats



def _sag_coupling_transition_mean(
    state: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    delta: torch.Tensor,
    lambda_squared: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the SAG-Coupling Gaussian mean and scalar noise scale for one step."""
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype) / _TIMESTEP_SCALE
    step_delta = delta.to(device=state.device, dtype=state.dtype)
    coefficient = 1.0 + 0.5 * lambda_squared * (1.0 - tau)
    drift = coefficient.view(-1, *([1] * (state.ndim - 1))) * velocity
    drift = drift + 0.5 * lambda_squared * state
    mean = state + drift * step_delta
    variance = (-step_delta * tau) * lambda_squared
    sigma = torch.sqrt(variance).view(-1, *([1] * (state.ndim - 1)))
    return mean, sigma


def _draw_uniform(
    reference: torch.Tensor,
    generator: Optional[torch.Generator],
    execution_timing: SAGCouplingExecutionTiming | None = None,
) -> torch.Tensor:
    random_device = reference.device if generator is None else torch.device(generator.device)
    if random_device.type == "cpu":
        with _cpu_span(execution_timing, "acceptance_random_cpu"):
            value = torch.rand((), generator=generator, device=random_device, dtype=torch.float32)
    else:
        with _cuda_span(execution_timing, "acceptance_random_gpu"):
            value = torch.rand((), generator=generator, device=random_device, dtype=torch.float32)
    if value.device.type == "cpu" and reference.device.type == "cuda":
        with _cuda_span(execution_timing, "acceptance_random_cpu_to_gpu"):
            return value.to(device=reference.device)
    return value.to(device=reference.device)


def _validate_draft_mode(draft_mode: str) -> str:
    normalized = str(draft_mode).strip().lower()
    if normalized not in _DRAFT_MODES:
        choices = ", ".join(sorted(_DRAFT_MODES))
        raise ValueError(f"`draft_mode` must be one of: {choices}; got {draft_mode!r}.")
    return normalized


def _clean_action_estimate(
    state: torch.Tensor,
    timestep: torch.Tensor,
    velocity: torch.Tensor,
) -> torch.Tensor:
    """Estimate the clean action at a confirmed positive-time window start."""
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype) / _TIMESTEP_SCALE
    return state - tau.view(-1, *([1] * (state.ndim - 1))) * velocity.to(dtype=state.dtype)


def _clean_action_draft_velocity(
    state: torch.Tensor,
    timestep: torch.Tensor,
    clean_action: torch.Tensor,
) -> torch.Tensor:
    """Recover a draft velocity from the frozen clean-action estimate."""
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype) / _TIMESTEP_SCALE
    return (state - clean_action) / tau.view(-1, *([1] * (state.ndim - 1)))


def sag_coupling_speculative_sample(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: TargetVelocityFn,
    noise_strength: float,
    proposal_noise_generator: Optional[torch.Generator] = None,
    acceptance_generator: Optional[torch.Generator] = None,
    window_size: int = 2,
    cache_endpoint_velocity: bool = True,
    state_dtype: Optional[torch.dtype] = None,
    draft_mode: str = "frozen_velocity",
    reuse_rejected_clean_action: bool = False,
    execution_timing: SAGCouplingExecutionTiming | None = None,
    noise_strength_schedule: Optional[list] = None,
) -> tuple[torch.Tensor, dict]:
    """Sample SAG-Coupling with speculative Gaussian draft windows.

    ``frozen_velocity`` holds the confirmed start velocity fixed.  The
    ``frozen_clean_action`` draft freezes the corresponding clean-action
    estimate and recomputes its velocity from every candidate predecessor.
    Target means are evaluated in one batch, then candidates are accepted in
    temporal order by the maximal coupling.  The first rejection uses the
    reflected target transition and invalidates the rest of the window.

    When ``reuse_rejected_clean_action`` is enabled, a rejected candidate's
    already-computed target velocity supplies the next window's draft
    clean-action estimate.  The reflected confirmed state is still included
    in that next window's target batch and its first transition is verified;
    the reused estimate is never treated as its target velocity.

    """
    _validate_inputs(initial_state, timesteps, deltas, noise_strength)
    if int(window_size) < 2:
        raise ValueError(f"`window_size` must be at least 2, got {window_size}")
    if float(noise_strength) == 0.0:
        raise ValueError("Speculative SAG-Coupling requires positive `noise_strength`.")
    draft_mode = _validate_draft_mode(draft_mode)
    if reuse_rejected_clean_action and draft_mode != "frozen_clean_action":
        raise ValueError(
            "`reuse_rejected_clean_action` requires `draft_mode=frozen_clean_action`."
        )
    lam_schedule = None
    if noise_strength_schedule is not None:
        lam_schedule = [float(x) for x in noise_strength_schedule]
        if len(lam_schedule) != deltas.numel():
            raise ValueError(
                f"`noise_strength_schedule` must have one value per step "
                f"({deltas.numel()}), got {len(lam_schedule)}."
            )
    lambda_squared = float(noise_strength) ** 2
    state = _initialize_state(initial_state, state_dtype)
    step_index = 0
    velocity: Optional[torch.Tensor] = None
    velocity_from_endpoint_cache = False
    reused_clean_action: Optional[torch.Tensor] = None
    reused_clean_action_source: Optional[str] = None
    stats = {
        "window_count": 0,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "accepted_prefix_lengths": [],
        "window_advancements": [],
        "rejection_offsets": [],
        "reflection_count": 0,
        "cache_hits": 0,
        "cache_stores": 0,
        "cache_invalidations": 0,
        "delta_norms": [],
        "log_density_ratios": [],
        "theoretical_acceptance_probabilities": [],
        "actual_acceptances": [],
        "noise_scales": [],
        "state_dtype": str(state.dtype),
        "draft_mode": draft_mode,
        "reuse_rejected_clean_action": bool(reuse_rejected_clean_action),
        "window_start_sources": [],
        "reused_clean_action_starts": 0,
        "lambda_schedule": lam_schedule,
    }

    while step_index < timesteps.numel():
        if reused_clean_action is not None:
            start_source = reused_clean_action_source or "rejected_candidate_clean_action"
            stats["reused_clean_action_starts"] += 1
        elif velocity is None:
            velocity = _target_velocity(
                target_predictor,
                state,
                timesteps[step_index : step_index + 1].to(
                    device=state.device,
                    dtype=state.dtype,
                ),
                stats,
                execution_timing,
            )
            start_source = "fresh_target_velocity"
        elif velocity_from_endpoint_cache:
            stats["cache_hits"] += 1
            start_source = "endpoint_velocity_cache"
        else:
            start_source = "fresh_target_velocity"
        velocity_from_endpoint_cache = False
        stats["window_start_sources"].append(start_source)

        clean_action = None
        if draft_mode == "frozen_clean_action":
            if reused_clean_action is not None:
                clean_action = reused_clean_action
            else:
                if velocity is None:
                    raise AssertionError("Missing target velocity at exact clean-action start.")
                clean_action = _clean_action_estimate(
                    state,
                    timesteps[step_index : step_index + 1],
                    velocity,
                )
        elif velocity is None:
            raise AssertionError("Frozen-velocity drafts require a target start velocity.")

        window_steps = min(int(window_size), timesteps.numel() - step_index)
        draft_steps = window_steps
        stats["window_count"] += 1

        candidate_states: list[torch.Tensor] = []
        draft_means: list[torch.Tensor] = []
        draft_noises: list[torch.Tensor] = []
        noise_scales: list[torch.Tensor] = []
        predecessor = state
        for offset in range(draft_steps):
            with _cuda_span(execution_timing, "draft_state_update"):
                if draft_mode == "frozen_clean_action" and (
                    offset > 0 or reused_clean_action is not None
                ):
                    if clean_action is None:
                        raise AssertionError("Clean-action draft estimate was not initialized.")
                    draft_velocity = _clean_action_draft_velocity(
                        predecessor,
                        timesteps[step_index + offset : step_index + offset + 1],
                        clean_action,
                    )
                else:
                    # At the window start this is algebraically equal to the
                    # clean-action draft velocity. Reusing the target value makes
                    # the first Gaussian transition bitwise identical in FP32.
                    draft_velocity = velocity
                mean, sigma = _sag_coupling_transition_mean(
                    predecessor,
                    draft_velocity,
                    timesteps[step_index + offset],
                    deltas[step_index + offset],
                    (lam_schedule[step_index + offset] ** 2)
                    if lam_schedule is not None else lambda_squared,
                )
            noise = _draw_noise(predecessor, proposal_noise_generator, execution_timing)
            with _cuda_span(execution_timing, "draft_state_update"):
                candidate = mean + sigma * noise
            draft_means.append(mean)
            draft_noises.append(noise)
            noise_scales.append(sigma)
            candidate_states.append(candidate)
            predecessor = candidate

        has_next_window = step_index + window_steps < timesteps.numel()
        # A last-position rejection needs the candidate's target velocity to
        # seed the following draft, even when exact endpoint caching is off.
        query_endpoint_velocity = has_next_window and (
            cache_endpoint_velocity or reuse_rejected_clean_action
        )
        target_start_velocity_is_queried = velocity is None
        queried_states = [state] if target_start_velocity_is_queried else []
        queried_timesteps = (
            [timesteps[step_index : step_index + 1]] if target_start_velocity_is_queried else []
        )
        candidate_predecessors = candidate_states[:-1]
        queried_states.extend(candidate_predecessors)
        queried_timesteps.extend(
            timesteps[step_index + 1 : step_index + 1 + len(candidate_predecessors)]
            .reshape(-1, 1)
            .unbind(0)
        )
        if query_endpoint_velocity:
            queried_states.append(candidate_states[-1])
            queried_timesteps.append(timesteps[step_index + window_steps : step_index + window_steps + 1])
        queried_velocities: Optional[torch.Tensor] = None
        if queried_states:
            queried_velocities = _target_velocity(
                target_predictor,
                torch.cat(queried_states, dim=0),
                torch.cat(queried_timesteps, dim=0).to(device=state.device, dtype=state.dtype),
                stats,
                execution_timing,
            )

        queried_offset = 0
        if target_start_velocity_is_queried:
            if queried_velocities is None:
                raise AssertionError("Missing target velocity for reused clean-action start.")
            target_start_velocity = queried_velocities[:1]
            queried_offset = 1
        else:
            if velocity is None:
                raise AssertionError("Missing target velocity at exact start.")
            target_start_velocity = velocity

        target_velocities = [target_start_velocity]
        if candidate_predecessors:
            if queried_velocities is None:
                raise AssertionError("Missing target velocities for speculative predecessors.")
            target_velocities.extend(
                queried_velocities[queried_offset + offset : queried_offset + offset + 1]
                for offset in range(len(candidate_predecessors))
            )
        endpoint_velocity = (
            queried_velocities[queried_offset + window_steps - 1 : queried_offset + window_steps]
            if query_endpoint_velocity and queried_velocities is not None
            else None
        )

        target_means = []
        predecessors = [state, *candidate_states[:-1]]
        for offset, predecessor in enumerate(predecessors[:draft_steps]):
            with _cuda_span(execution_timing, "target_transition_mean"):
                mean, _ = _sag_coupling_transition_mean(
                    predecessor,
                    target_velocities[offset],
                    timesteps[step_index + offset],
                    deltas[step_index + offset],
                    (lam_schedule[step_index + offset] ** 2)
                    if lam_schedule is not None else lambda_squared,
                )
            target_means.append(mean)

        delta_norms: list[float] = []
        log_ratios: list[float] = []
        theoretical_probabilities: list[float] = []
        actual_acceptances: list[bool] = []
        accepted_prefix_length = 0
        advancement = window_steps
        rejected = False

        for offset in range(draft_steps):
            with _cuda_span(execution_timing, "acceptance_probability_and_decision"):
                sigma_f32 = noise_scales[offset].float()
                delta_vector = (
                    draft_means[offset].float() - target_means[offset].float()
                ) / sigma_f32
                noise_f32 = draft_noises[offset].float()
                delta_norm = torch.linalg.vector_norm(delta_vector.reshape(-1))
                delta_norm_value = float(delta_norm.detach().item())
                log_ratio = -torch.sum(noise_f32 * delta_vector) - 0.5 * torch.sum(
                    delta_vector.square()
                )
                log_ratio_value = float(log_ratio.detach().item())
                theoretical_probability = 2.0 * torch.special.ndtr(-0.5 * delta_norm)
                theoretical_probability_value = float(theoretical_probability.detach().item())
                noise_scale_value = float(sigma_f32.detach().item())

            if delta_norm_value == 0.0:
                accepted = True
            else:
                log_uniform = torch.log(
                    _draw_uniform(state, acceptance_generator, execution_timing)
                )
                with _cuda_span(execution_timing, "acceptance_probability_and_decision"):
                    accepted = bool(
                        (
                            log_uniform
                            <= torch.minimum(log_ratio, torch.zeros_like(log_ratio))
                        ).item()
                    )

            delta_norms.append(delta_norm_value)
            log_ratios.append(log_ratio_value)
            theoretical_probabilities.append(theoretical_probability_value)
            actual_acceptances.append(accepted)
            stats["noise_scales"].append(noise_scale_value)

            if accepted:
                state = candidate_states[offset]
                accepted_prefix_length += 1
                stats["accepted_steps"] += 1
                continue

            if delta_norm_value == 0.0:
                raise AssertionError("Equal Gaussian transitions must always be accepted.")
            with _cuda_span(execution_timing, "reflection_correction"):
                unit_delta = delta_vector / delta_norm
                reflected_noise = noise_f32 - 2.0 * unit_delta * torch.sum(unit_delta * noise_f32)
                state = target_means[offset].float() + sigma_f32 * reflected_noise
                if state_dtype is None:
                    state = state.to(dtype=initial_state.dtype)
            stats["rejected_steps"] += 1
            stats["reflection_count"] += 1
            stats["rejection_offsets"].append(offset)
            advancement = offset + 1
            rejected = True
            next_step_index = step_index + advancement
            if (
                reuse_rejected_clean_action
                and next_step_index < timesteps.numel()
                and draft_mode == "frozen_clean_action"
            ):
                rejected_velocity = (
                    target_velocities[offset + 1]
                    if offset + 1 < window_steps
                    else endpoint_velocity
                )
                if rejected_velocity is None:
                    raise AssertionError(
                        "A nonterminal rejected candidate must have a target velocity to reuse."
                    )
                reused_clean_action = _clean_action_estimate(
                    candidate_states[offset],
                    timesteps[next_step_index : next_step_index + 1],
                    rejected_velocity,
                )
                reused_clean_action_source = "rejected_candidate_clean_action"
            else:
                reused_clean_action = None
                reused_clean_action_source = None
            break

        stats["delta_norms"].append(delta_norms)
        stats["log_density_ratios"].append(log_ratios)
        stats["theoretical_acceptance_probabilities"].append(theoretical_probabilities)
        stats["actual_acceptances"].append(actual_acceptances)
        stats["accepted_prefix_lengths"].append(accepted_prefix_length)
        stats["window_advancements"].append(advancement)
        step_index += advancement

        if rejected:
            if endpoint_velocity is not None:
                stats["cache_invalidations"] += 1
            velocity = None
        elif endpoint_velocity is not None:
            velocity = endpoint_velocity
            velocity_from_endpoint_cache = True
            reused_clean_action = None
            reused_clean_action_source = None
            stats["cache_stores"] += 1
        else:
            velocity = None
            reused_clean_action = None
            reused_clean_action_source = None

    return state, stats
