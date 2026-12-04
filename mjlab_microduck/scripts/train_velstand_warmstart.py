"""Run-9 VelStand: warm-start the get-up primitive, then PPO adds the gait.

WHY THIS EXISTS. Rounds 4-8 all trained the recovery from a random/zero
exploration policy and relied on the gate-squeeze curriculum to bootstrap a
get-up motion. Every one of them measured 0 % closed-loop recovery: PPO never
found the motion, and even run-8's non-zero training ``recovery_success`` was
momentum-assisted transient tilts (best reachable tilt ~63 deg, apex z pinned at
the prone ceiling) -- not a rise.

Meanwhile the STANDUP task does solve this: its actor crosses the same 25 deg /
0.095 m gate 100 % of the time, median 0.64 s (see README_ONNX_INFERENCE.md and
the closed-loop probe). And the two tasks share the EXACT actor tensor shapes --
61D observation, 512-256-128-14 MLP, 14D action -- verified by loading the two
checkpoints side by side. So instead of asking PPO to rediscover a solved
behaviour, we SEED it: load standup's actor into the velstand runner at iter 0,
then let PPO learn the velocity gait on top while the recovery-gate rewards
(locked at their final tightness from step 0 via ``warmstart=True`` in the cfg)
defend the inherited get-up.

The load is deliberately actor-only: the critic obs differs between the tasks,
so a fresh critic is re-learned rather than seeded with a mismatched value
function, and the optimizer / iteration counter are NOT restored (this is a
warm-start, not a resume -- the run-9 curriculum is anchored at absolute iter 0).

Usage:
  uv run python scripts/train_velstand_warmstart.py \
      --teacher logs/rsl_rl/mjlab_microduck_standup/2026-11-14_19-32-25/model_2499.pt \
      --num-envs 8192 --iterations 15000
"""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg, MicroduckVelStandRlCfg,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", default=None,
                    help="standup model_*.pt whose ACTOR seeds the get-up motion "
                         "(fresh warm-start). Omit when using --resume.")
    ap.add_argument("--resume", default=None,
                    help="FULL resume of a prior velstand run checkpoint (actor+"
                         "critic+optimizer+iteration). Used to continue run-9 "
                         "under changed hyperparameters (e.g. a higher entropy "
                         "to break the warm-start stand attractor) instead of "
                         "re-burning the bootstrap iters.")
    ap.add_argument("--entropy-coef", type=float, default=None,
                    help="override agent.algorithm.entropy_coef")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--iterations", type=int, default=15000,
                    help="ADDITIONAL iterations (rsl_rl learn() runs "
                         "start_it + this). On --resume, pass how many MORE to "
                         "run from the restored iteration.")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.teacher is None and args.resume is None:
        ap.error("give either --teacher (fresh warm-start) or --resume")
    for pth in (args.teacher, args.resume):
        if pth and not Path(pth).exists():
            raise FileNotFoundError(pth)

    configure_torch_backends()

    # warmstart=True -> gate + recovery economics pinned at final tightness from
    # step 0 (they defend the seeded get-up instead of bootstrapping it).
    env_cfg = make_microduck_velstand_env_cfg(warmstart=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent_cfg = MicroduckVelStandRlCfg
    agent_cfg.seed = args.seed
    if args.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = args.entropy_coef
        print(f"[INFO] entropy_coef overridden -> {args.entropy_coef}", flush=True)

    base_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)

    log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = "-ws9r" if args.resume else "-ws9"
    if args.entropy_coef is not None:
        suffix += f"-e{args.entropy_coef:g}"
    log_dir_name += f"_{agent_cfg.run_name}{suffix}"
    log_dir = log_root / log_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))
    print(f"[INFO] Logging run-9 warm-start in: {log_dir}", flush=True)

    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), str(log_dir), args.device)

    if args.resume:
        # Continue a prior run-9 checkpoint under changed hyperparameters: full
        # load (actor+critic+optimizer+iteration) so training resumes from the
        # restored iteration and the new entropy_coef / reward weights apply.
        print(f"[INFO] Full-resume from: {args.resume}", flush=True)
        runner.load(args.resume, strict=True, map_location=args.device)
        print(f"[INFO] Resumed at iteration "
              f"{runner.current_learning_iteration}", flush=True)
    else:
        # Seed the get-up primitive: actor weights (incl. its obs normalizer, whose
        # 61D layout is shared) from the standup teacher, strict=True so a shape
        # mismatch aborts instead of silently skipping. Fresh critic + optimizer,
        # iteration stays at 0.
        print(f"[INFO] Warm-start actor from: {args.teacher}", flush=True)
        runner.load(args.teacher, load_cfg={"actor": True}, strict=True,
                    map_location=args.device)
        assert runner.current_learning_iteration == 0, \
            "warm-start must NOT restore the teacher's iteration counter"

    runner.learn(num_learning_iterations=args.iterations,
                 init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
