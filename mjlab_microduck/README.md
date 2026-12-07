# MjLab Microduck

This repository contains Reinforcement Learning (RL) environments for Microduck, a compact, low-cost, fully open-source small humanoid robot. 


## Install

Then, clone this repository and run the following command in your terminal:
```
uv sync
```

## Using a velocity agent

```
uv run play Mjlab-Velocity-Microduck --checkpoint-file src/mjlab_microduck/agents/velocity.pt
```

To push the robot while playing, double-click on the trunk in the simulation window, then hold the left-ctrl key and right-click and drag to apply a force.

## Tasks and observation contract

Nine task ids share one observation contract -- the kick is registered once per
foot -- so the runtime can feed every policy from a single buffer. What differs
between them is only the meaning of the 3D `twist` slot at the front of the
command vector:

| Task id | Policy file | `twist` slot | Purpose |
| :--- | :--- | :--- | :--- |
| `Mjlab-Velocity-Microduck` | `walk.onnx` | `(vx, vy, vtheta)` | walk / turn on a twist command, track head-pose commands |
| `Mjlab-Stand-Microduck` | `stand.onnx` | zeros | hold the stance under pushes, never step, still track head-pose commands |
| `Mjlab-SitStand-Microduck` | `sitstand.onnx` | `[sit_flag, 0, 0]` | sit down / stand up on a binary posture flag |
| `Mjlab-GroundPick-Microduck` | `groundpick.onnx` | `[cos(2*pi*phi), sin(2*pi*phi), 0]` | one periodic bow that brings the bill low, then rises |
| `Mjlab-StandUp-Microduck` | `standup.onnx` | near-zero | roll / push / rise back upright from any fallen pose |
| `Mjlab-Roulade-Microduck` | `roulade.onnx` | near-zero | roll once over the head and land back on the feet |
| `Mjlab-BallKick-Right-Microduck` | `ballkick.onnx` | near-zero | kick a 70 mm / 15 g ball forward off the RIGHT foot |
| `Mjlab-BallKick-Left-Microduck` | `ballkick_left.onnx` | near-zero | kick the same ball forward off the LEFT foot |
| `Mjlab-VelStand-Microduck` | `velstand.onnx` | `(vx, vy, vtheta)` | walk on a twist command AND get up again, in one policy |

Four of these rows pad the `head_pose(4)` slot with zeros (`groundpick`, `roulade`, and
the two kicks): the bill, the roll and the kick *are* the gesture, so an idle glance
written into the head slot would fight them; `standup` keeps the head live. `roulade`
and both kicks also carry a near-zero `twist` and zero `body_pose`, like `standup` --
there is nothing to steer during a move that lasts one episode. `Mjlab-VelStand-Microduck`
is the exception among the new rows: it is the walking command distribution, because
it is meant to replace `walk.onnx` rather than sit next to it (see the runtime's
`SELF_RECOVERING_POLICY_SLOTS`).

Five more ids (`*-Rough-Microduck`, see [Rough-terrain variants](#rough-terrain-variants))
retrain five of these on a generated ground. They share this contract and these
policy files, so they are not separate rows: the runtime cannot tell them apart.

```
actor obs (61) = base_ang_vel(3) + projected_gravity(3) + joint_pos(14)
               + joint_vel(14) + last_action(14) + command(13)
command (13)   = twist(3) + head_pose(4) + body_pose(6)
```

## Transferring to the real robot

The transfer on the real robot is always a challenge due to the sim-to-real gap. However, the policies trained in this repository have been successfully transferred to the real Microduck robot. It is possible due to a combination of domain randomization and a well-tuned modelisation of the actuators (delays, friction, voltage drop, current clipping, etc.). This modelisation is done using the [BAM](https://github.com/Rhoban/bam) library.

## Training your own agent

You can modify the environment configuration at `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py`.

Start the training with:

```
uv run train Mjlab-Velocity-Microduck \
  --env.scene.num-envs 4096 \
  --agent.logger tensorboard \
  --agent.resume True
uv run tensorboard --logdir logs/rsl_rl/mjlab_microduck_velocity/
```

Once training is complete, play back a checkpoint with:

```
uv run play Mjlab-Velocity-Microduck --checkpoint-file [path to your checkpoint]
```

Where `[path to your checkpoint]` is typically located at `logs/rsl_rl/mjlab_microduck_velocity/[date]/model_[number].pt`.

You can also play back the last checkpoint in wandb with:

```
uv run play Mjlab-Velocity-Microduck --wandb-run-path [path to your wandb run]
```

Where `[path to your wandb run]` is available in the Overview tab of your wandb run.

The stand policy is trained the same way, from a config derived from the velocity one (zero twist command, gait rewards off, in-air penalty on from step 0):

```
uv run train Mjlab-Stand-Microduck --env.scene.num-envs 8192 --agent.logger tensorboard
```

Its logs land in `logs/rsl_rl/mjlab_microduck_stand/`.

### Posture policies

The three posture tasks are trained with the same command and land in
`logs/rsl_rl/mjlab_microduck_sitstand/`, `..._groundpick/`, `..._standup/`:

```
uv run train Mjlab-SitStand-Microduck --env.scene.num-envs 4096 --agent.logger tensorboard
uv run train Mjlab-GroundPick-Microduck --env.scene.num-envs 4096 --agent.logger tensorboard
uv run train Mjlab-StandUp-Microduck  --env.scene.num-envs 4096 --agent.logger tensorboard
```

The training `neck_pitch`, `head_pitch`, `head_yaw` and `head_roll` ranges now
match `microduck_rl` in both robot XML variants. Existing checkpoints were trained
with the old smaller action ranges and must be retrained to use the expanded
simulation workspace.

`groundpick` now follows the production task-space recipe: a 4.0 s cycle with
1.5 s descent, 0.2 s low hold, 1.5 s rise and 0.8 s upright rest. The Gaussian mouth
reward targets the floor (`z=0 m`, `std=0.10 m`), a second reward points the bill
downward, and head contact above 1 N is penalised separately. The expanded neck
workspace lets the policy discover the reach; there is no 35° trunk reference,
SIT knee-fold target or five-stage depth gate.

Separate leg and neck HOME rewards (`6.0` each) and return-upright (`4.0`) restore
STAND after the low hold. Neck speed costs `-0.1` during both descent and the low
hold, but not during the return stroke. Action-rate smoothness follows production
(`-0.8 → -1.5 → -2.0` at iterations `0 / 250 / 500`); the training budget is 20,000
iterations with checkpoints every 250. Tutorial-specific flat-foot and head-contact
safety terms remain active. Pushes start at iteration 3000 because the tutorial's
simplified BAM uses `kp_fw=125`, rather than production's `200`.

Open-loop and pinned-geometry probes remain diagnostics only: neither proves that
the pose is passively stable or that a closed-loop policy can balance there.

After these reward changes, train from scratch (do not pass `--agent.resume True`)
and use a checkpoint from the new run; an old `groundpick.onnx` does not change.



Before changing anything in them, re-measure the numbers they hard-code:

```
uv run python scripts/measure_posture_heights.py --backend bam    # STAND_Z / SIT_Z, fall heights
uv run python scripts/measure_ground_pick_reach.py --backend bam --hold 0.2  # free transition diagnostic
```


```
uv run play Mjlab-SitStand-Microduck --checkpoint-file /home/dev_common/lizhifeng/project/duck/Microduck-build-tutorial/mjlab_microduck/logs/rsl_rl/mjlab_microduck_sitstand/2026-11-12_17-15-32/model_3000.pt
uv run play Mjlab-GroundPick-Microduck --checkpoint-file [path to your checkpoint]
uv run play Mjlab-StandUp-Microduck --checkpoint-file [path to your checkpoint]
```

### Roulade, ball kick and velstand

The three remaining runs use the same entry point and land in
`logs/rsl_rl/mjlab_microduck_roulade/`, `..._ball_kick_right/`,
`..._ball_kick_left/` and `..._velstand/`:

```
uv run train Mjlab-Roulade-Microduck        --env.scene.num-envs 4096 --agent.logger tensorboard
uv run train Mjlab-BallKick-Right-Microduck --env.scene.num-envs 4096 --agent.logger tensorboard
uv run train Mjlab-BallKick-Left-Microduck  --env.scene.num-envs 4096 --agent.logger tensorboard
uv run train Mjlab-VelStand-Microduck       --env.scene.num-envs 8192 --agent.logger tensorboard
```

- **velstand** adds no behaviour, it merges two the router keeps apart: it is the
  walking recipe plus a recovery layer gated on trunk tilt, so a duck toppled
  mid-stride gets up inside the same episode instead of waiting for the router to
  notice. It keeps the *walking* hyperparameters (15000 iterations, gamma 0.99) and
  not the standup ones, because its primary objective is still the walk.


### Rough-terrain variants

Five extra task ids retrain the same five policies on a generated ground instead of
an infinite plane:

| Task id | Retrain of | Exports to |
| :--- | :--- | :--- |
| `Mjlab-Velocity-Rough-Microduck` | `Mjlab-Velocity-Microduck` | `walk.onnx` |
| `Mjlab-SitStand-Rough-Microduck` | `Mjlab-SitStand-Microduck` | `sitstand.onnx` |
| `Mjlab-GroundPick-Rough-Microduck` | `Mjlab-GroundPick-Microduck` | `groundpick.onnx` |
| `Mjlab-StandUp-Rough-Microduck` | `Mjlab-StandUp-Microduck` | `standup.onnx` |
| `Mjlab-VelStand-Rough-Microduck` | `Mjlab-VelStand-Microduck` | `velstand.onnx` |

Nothing about the robot changes: no new part, no new sensor, no new observation.
The `height_scan` terms are already deleted from both observation groups, so the
terrain reaches the reward stack through the `foot_height_scan` ray sensor only and
the actor still sees the same 61 numbers. A rough checkpoint therefore drops into
exactly the same `agents/*.onnx` slot as its flat twin and the runtime needs no
change -- rough is a robustness retrain, not a new capability.

The grid (`MICRODUCK_ROUGH_TERRAINS_CFG`, 10 rows x 20 columns of 8 m patches) is
deliberately far gentler than mjlab's default `ROUGH_TERRAINS_CFG`, because the
printed duck can only lift its feet 1-2 cm:

| Column | Share | Hardest row |
| :--- | :--- | :--- |
| `flat` | 25% | — |
| `pyramid_stairs` | 25% | 1.5 cm steps |
| `random_grid` | 30% | 1 cm cobbles (0.45 m cells) |
| `pyramid_slope` | 20% | 5.7° slopes |

`BoxInvertedPyramidStairs` is excluded on purpose: a pit column parks the patch
origin below the world floor, so the spawn lands inside it. Terrain box contacts are
softened (`solref` 0.02 → 0.04 s on the terrain body only) because the hard edges
between neighbouring boxes destabilise the solver when a foot lands on one, and the
runs get the same hardened contact budget the posture tasks already carry.

Two things the port settles on the way, both inert on flat ground:


```
uv run train Mjlab-Velocity-Rough-Microduck --env.scene.num-envs 8192 --agent.logger tensorboard
uv run play  Mjlab-Velocity-Rough-Microduck --checkpoint-file [path to your checkpoint]
```


## Exporting a policy to ONNX

A ONNX is generated during training with the latest checkpoint, but if you want to export a specific checkpoint, you can do so with the following command:

```
uv run python src/mjlab_microduck/scripts/export_onnx.py --checkpoint [path to your checkpoint]
```

Copy the result to the deployment repository under `microduck/src/agents/`, using
the file name of its task:

| Trained task | Deployment file |
| :--- | :--- |
| `Mjlab-Velocity-Microduck` | `microduck/src/agents/walk.onnx` |
| `Mjlab-Stand-Microduck` | `microduck/src/agents/stand.onnx` |
| `Mjlab-SitStand-Microduck` | `microduck/src/agents/sitstand.onnx` |
| `Mjlab-GroundPick-Microduck` | `microduck/src/agents/groundpick.onnx` |
| `Mjlab-StandUp-Microduck` | `microduck/src/agents/standup.onnx` |
| `Mjlab-Roulade-Microduck` | `microduck/src/agents/roulade.onnx` |
| `Mjlab-BallKick-Right-Microduck` | `microduck/src/agents/ballkick.onnx` |
| `Mjlab-BallKick-Left-Microduck` | `microduck/src/agents/ballkick_left.onnx` |
| `Mjlab-VelStand-Microduck` | `microduck/src/agents/velstand.onnx` |

The five `*-Rough-Microduck` task ids export to the same nine files: they share the
observation contract and the action layout with their flat twin, so the router
cannot tell them apart -- which is the point.

The two posture policies that closed their tasks (sitstand run
`2026-11-14_19-32-14` `model_2499`, standup run `2026-11-14_19-32-25`
`model_2499`) are installed there as `sitstand.onnx` and `standup.onnx`.


Inference and evaluation scripts live in `scripts/` — see
[scripts/README_ONNX_INFERENCE.md](scripts/README_ONNX_INFERENCE.md).
`scripts/infer_onnx_viser.py` replays an exported ONNX inside this repository's
own (correct) model, which is the recommended way to eyeball a new policy before
it goes near the robot.

## Tests

The 61D contract is locked by `tests/test_61d_obs_contract.py`:

```
uv run --group dev pytest tests -q
```
