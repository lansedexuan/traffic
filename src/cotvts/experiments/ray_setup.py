"""Ray worker setup hook for checkpoint evaluation.

RLlib rollout workers are separate processes. When restoring a checkpoint with
``PPO.from_checkpoint``, each worker must register the environment name used
during training (e.g. ``CoTV-v0``) before it can create the env. The driver's
``register_env`` call is not visible to workers, so we register from a hook
that reads the flow params from an env var.

Used by ``scripts/evaluate.py``; not needed for normal training.
"""
from __future__ import annotations

import os


def setup_worker() -> None:
    """Register the CoTV env inside a Ray rollout worker."""
    fp_json = os.environ.get("COTV_FLOW_PARAMS_JSON", "")
    if not fp_json:
        return

    from flow.utils.rllib import get_flow_params
    from flow.utils.registry import make_create_env
    from ray.tune.registry import register_env

    flow_params = get_flow_params({"env_config": {"flow_params": fp_json}})

    # Workers should not write into the evaluation output dir.
    worker_emission = os.environ.get("COTV_WORKER_EMISSION_PATH", "")
    if worker_emission:
        os.makedirs(worker_emission, exist_ok=True)
        sim = flow_params.get("sim") or flow_params.get("sim_params")
        if sim is not None:
            sim.emission_path = worker_emission

    create_env, gym_name = make_create_env(params=flow_params, version=0)

    use_its = os.getenv("USE_ITS", "0") == "1"
    if use_its:
        from flow.envs.multiagent.iTransformer import ITSPredictorWrapper

        def create_env_with_its(config=None):
            base = create_env(config)
            idx = 0
            if config is not None:
                if hasattr(config, "worker_index"):
                    idx = config.worker_index
                elif isinstance(config, dict):
                    idx = config.get("worker_index", 0)
            return ITSPredictorWrapper(
                base,
                ckpt_path=None,  # reads ITS_CKPT
                h_used=int(os.getenv("ITS_H_USED", "3")),
                worker_idx=idx,
            )

        register_env(gym_name, create_env_with_its)
    else:
        register_env(gym_name, create_env)
