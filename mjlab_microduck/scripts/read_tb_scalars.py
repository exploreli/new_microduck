# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Print selected tensorboard scalars of a run, spaced out, on one screen.

The posture task configs (``microduck_standup_env_cfg.py``,
``microduck_sitstand_env_cfg.py``) argue their recipe decisions from logged
numbers -- ``fallen_tax`` vs ``recovery_success``, ``posture_composite`` vs the
head terms -- and those only exist in the event file. The cfg comments used to
cite ad-hoc /tmp readers for them, which is how a measurement becomes
unreproducible the moment someone reboots. This is the one reader.

Usage:
  uv run python scripts/read_tb_scalars.py logs/rsl_rl/mjlab_microduck_standup/<ts>
  uv run python scripts/read_tb_scalars.py <run dir> --last
  uv run python scripts/read_tb_scalars.py <run dir> --grep stand_attainment

Substring matching is deliberately loose: a renamed term should still surface.
With no --grep the default tag set is the one the cfg comments quote.
"""

import argparse
import glob
import os

DEFAULT_TAGS = (
    # standup
    "recovery_success", "fallen_tax", "standing_composite", "recovery_gate",
    "ground_state_mix", "spawn_elan", "upright_progress", "height_progress",
    # sitstand
    "posture_composite", "posture_stillness", "posture_pose_legs",
    "posture_height", "rise_bootstrap", "stand_attainment", "head_pose_bias",
    "head_pose_tracking", "upright_while_tall", "rise_speed", "descent_speed",
    "action_rate_l2",
    # both
    "mean_reward", "mean_episode_length",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", help="a run directory holding events.out.tfevents.*")
    ap.add_argument("--grep", default=None,
                    help="substring filter over scalar tag names")
    ap.add_argument("--points", type=int, default=12,
                    help="how many samples to print per tag (default 12)")
    ap.add_argument("--last", action="store_true",
                    help="print only the final value of each matching tag")
    args = ap.parse_args()

    from tensorboard.backend.event_processing import event_accumulator

    events = sorted(glob.glob(os.path.join(args.run_dir, "events.out.tfevents.*")))
    if not events:
        raise SystemExit(f"no event file under {args.run_dir}")

    ea = event_accumulator.EventAccumulator(args.run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    needle = args.grep
    if needle:
        wanted = [t for t in tags if needle in t]
    else:
        wanted = [t for t in tags if any(k in t for k in DEFAULT_TAGS)]
    if not wanted:
        print(f"no matching tags among {len(tags)}; try --grep. Available:")
        for t in sorted(tags):
            print(f"  {t}")
        return

    for tag in sorted(wanted):
        scalars = ea.Scalars(tag)
        if not scalars:
            continue
        if args.last:
            print(f"{tag}\n   iter {scalars[-1].step}: {scalars[-1].value:.4f}")
            continue
        stride = max(1, len(scalars) // args.points)
        pts = " ".join(f"{s.step}:{s.value:.4f}" for s in scalars[::stride])
        print(f"{tag}\n   {pts}")


if __name__ == "__main__":
    main()
