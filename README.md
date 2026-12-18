# Qflex Pick and Place

Train and evaluate policies that pick a target apple from a tree and place it in
a mounted basket. The simulated Unitree G1 has a fixed base; the policy controls
seven left-arm and seven left-hand joints for the whole episode.

Qflex and a matched PPO baseline share the same observations (86 values),
actions (14 bounded joint commands), reward, reset scenarios, training budgets,
and evaluation. Each learner can start cold or from an IK-teacher actor.

## Requirements

- **Software tests:** Python 3.12 (CPU only).
- **Simulation:** Linux, a supported NVIDIA GPU, Isaac Lab v2.0.2, and Isaac
  Sim 4.5 with compatible Torch and JAX. Set `OMNI_KIT_ACCEPT_EULA=YES` after
  accepting NVIDIA's license.

## Installation

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/harvest_training/qflex-cpu.txt
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s tests
```

For PPO, install the pinned dependencies into an overlay of the Isaac
environment:

```sh
python -m pip install --no-deps --target outputs/ppo_deps \
  -r configs/harvest_training/ppo-cpu.txt
export PYTHONPATH="$PWD/outputs/ppo_deps${PYTHONPATH:+:$PYTHONPATH}"
```

## Usage

### 1. Prepare scenes

```sh
python scripts/prepare_cases.py --selection-policy fixed_budget_final --output outputs/scenes
```

This verifies bundled file hashes, resolves asset paths, and prints the working
manifest path. Use the same manifest for every condition being compared, and
prepare a fresh one after moving the checkout or changing sources.

| Split | Trees | Targets | Reset scenarios |
| --- | ---: | ---: | ---: |
| Training | 3 | 9 | 27 |
| Validation | 2 | 3 | 9 |
| Test | 3 | 3 | 21 |

### 2. Train

```sh
MANIFEST=outputs/scenes/plan/test_tree_expansion_v5/comparison_manifest_v5.json

python scripts/run_qflex_experiment.py \
  --config configs/harvest_training/comparison_v1.json \
  --manifest "$MANIFEST" --profile pilot \
  --algorithm qflex --mode cold --seed 0 \
  --output outputs/qflex_cold_seed0
```

Without `--execute` the launcher only validates the configuration and prints
the run plan. Add `--execute` in the simulator environment to train.

| Option | Values |
| --- | --- |
| `--algorithm` | `qflex`, `ppo` |
| `--mode` | `cold`, `actor_warm_start` (requires `--actor-checkpoint PATH`) |
| `--profile` | `pilot` (2,048 transitions), `comparison` (16,384 transitions) |
| `--seed` | `0`, `1`, `2` (paired with schedule seeds 1000–1002) |
| `--objective` | `full_task` (default), `acquisition_v1`, `retention_v1` |
| `--reward-version` | `v3` (default), `v4` |

Use a fresh output directory per run. Run `--help` for all options.

### 3. Evaluate

```sh
python scripts/eval_qflex_full_task.py \
  --manifest "$MANIFEST" \
  --binding outputs/qflex_cold_seed0/binding.json \
  --checkpoint outputs/qflex_cold_seed0/cold_or_warm_final.pkl \
  --output outputs/qflex_cold_seed0_validation --split validation
```

PPO runs save `ppo_final.pt`. The run binding selects the learner. Add
`--execute` to simulate. Evaluation
uses deterministic policies on the original scenarios, and the source files and
manifest must match the hashes recorded in the binding.

## Configuration

Experiment profiles live in `configs/harvest_training/`:

| Config | Purpose |
| --- | --- |
| `comparison_v1.json` | Default cold vs. warm-start comparison protocol |
| `end_to_end_v*.json` | Full-task reset curriculum (formation → approach → reach → nominal) |
| `stage1_*.json`, `rehearsal_v1.json` | Grasp-acquisition and retention pilots |
| `warm_extraction_v*.json`, `hierarchical_*.json` | Training-only extraction studies (no placement) |
| `corrective_bc_v1.json` | Offline corrective behavior cloning from IK labels |
| `teacher_closure_v1.json` | IK-teacher grasp closure pose |

Defaults: one world, 900-control episodes, batch size 32, Adam (lr 3e-4),
discount 0.999, and two 64-unit hidden layers. Qflex uses four flow steps and
two Q-guidance steps. PPO uses 256-control rollouts, four epochs, eight
minibatches, GAE λ 0.95, and clip 0.2.

## Task and reward

An episode succeeds only when the target apple is grasped, detached, carried,
released, and resting stably inside the basket.

| Reward term (v3) | Weight |
| --- | ---: |
| Approach progress | 1 |
| Transport progress | 2 |
| First verified grasp | 0.5 |
| Verified detachment | 2 |
| First carry | 1 |
| First release inside basket | 1 |
| Verified placement | 20 |
| Physical failure or deadline | −10 |

Milestones pay once per episode. Reward v4 adds small pre-grasp contact bonuses
(at most 0.22 per episode). Evaluation always reports v3 returns.

## Repository layout

```
harvest_rl/        Environment, task logic, verifiers, and training code
scripts/           Scene preparation, training, evaluation, and diagnostics
configs/           Experiment profiles and pinned dependencies
cases/             Bundled tree scenes, assets, and reset scenarios
tests/             CPU software tests
verification/      Recorded native-simulation checks
third_party/qflex  Upstream Qflex implementation
```

`PACKAGE_STATUS.json` summarizes verification status, and `SOURCE_SHA256SUMS`
lists file hashes (`shasum -a 256 -c SOURCE_SHA256SUMS`).

## License

The Qflex implementation in `third_party/qflex` is licensed under Apache-2.0.
Bundled orchard assets are covered by `cases/ORCHARDBENCH_LICENSE`; see the
license files alongside each asset.
