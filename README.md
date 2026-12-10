# Qflex Pick and Place

Train and evaluate Qflex policies for picking a target apple from a tree and
placing it in a mounted basket. The simulated Unitree G1 has a fixed base. The
policy controls seven left-arm joints and seven left-hand joints throughout the
episode.

The repository supports cold initialization and actor initialization from an
IK teacher. Both conditions share observations, actions, reward, scene requests,
reset variation, training budgets, and evaluation logic.

## Requirements

- Python 3.12 for CPU software tests.
- Linux, a supported NVIDIA GPU, Isaac Lab v2.0.2, Isaac Sim 4.5, and compatible
  Torch and JAX dependencies for simulation.
- A separate Python environment for each dependency configuration.

Install CPU dependencies and run tests from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/harvest_training/qflex-cpu.txt
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s tests
```

The CPU requirements support software tests. Simulation uses a compatible Isaac
Python environment. Set `OMNI_KIT_ACCEPT_EULA=YES` after accepting NVIDIA's license.

## Prepare scenes

The package includes robot and apple assets, tree scenes, admission records,
reach checks, and reset scenarios.

| Split | Trees | Targets | Reset scenarios |
| --- | ---: | ---: | ---: |
| Training | 3 | 9 | 27 |
| Validation | 2 | 3 | 9 |
| Test | 3 | 3 | 21 |

Reset scenarios vary arm and hand joints, base position and yaw, and stem break
force within screened bounds. Teacher collection and actor fitting use training
scenarios. Validation and test trees are held out from training.

Create a working scene directory.

```sh
python scripts/prepare_cases.py --output outputs/scenes
```

The command checks bundled file hashes, resolves asset paths, updates dependent
document hashes, and prints the working manifest path. Use that manifest for
both conditions. Create a new working directory after moving the checkout.
The manifest defines the shared simulator lock.

## Policy and training

The policy receives 86 state and geometry values and produces 14 bounded joint
commands. A shared governor scales arm commands before execution. Replay stores
the policy command, reward, measured next observation, and terminal status.

The default network has two 64-unit hidden layers, four flow integration steps,
two inner Q-guidance steps, and discount 0.999. The configuration is defined in
`scripts/train_qflex_full_task.py:frozen_config`.

- `scripts/train_qflex_full_task.py` runs cold or actor-initialized training.
- `scripts/eval_qflex_full_task.py` evaluates a frozen checkpoint.
- `scripts/check_qflex_warm_handoff.py` validates actor compatibility and paired
  cold/warm configurations.

Use the experiment launcher below for the versioned protocol. The underlying
trainer accepts a manifest, output directory, learner seed, schedule seed,
episode count, transition budget, episode control limit, and wall-time limit.
The default command validates configuration. Add `--execute` to run simulation.
Use `--help` for argument names and defaults.

Warm initialization accepts a trusted `AcquisitionQflex` checkpoint with the
same architecture. It copies the flow and reference actors and normalization
state into a learner with fresh critics, optimizers, replay, and RL counters.

## Experiment configuration

`configs/harvest_training/comparison_v1.json` defines the shared training and
evaluation protocol. Learner seeds 0, 1, and 2 pair with schedule seeds 1000,
1001, and 1002 in both conditions.

| Setting | Pilot | Comparison, per seed and condition |
| --- | ---: | ---: |
| Online transitions | 2,048 | 16,384 |
| Wall-time ceiling | 6 hours | 48 hours |
| Checkpoint interval | 512 controls | 2,048 controls |
| Learner seeds | 0 | 0, 1, 2 |
| Validation checkpoints | 0 and 2,048 | 0, 4,096, 8,192, 16,384 |
| Final test | Disabled | Completed final checkpoint |

Both profiles use one world, a 900-control episode limit, batches of 32,
Adam with learning rate 0.0003, and one learner update per control after 256
collected controls. Replay capacity is 16,384. The episode schedule allows up
to one episode per transition, so frequent failures can consume the complete
transition allowance. Ordinary policy failures end the episode and allow
collection to continue. Infrastructure errors terminate the run.

Prepare the manifest with the experiment checkpoint policy.

```sh
python scripts/prepare_cases.py --selection-policy fixed_budget_final --output outputs/scenes
python scripts/run_qflex_experiment.py \
  --manifest outputs/scenes/plan/test_tree_expansion_v5/comparison_manifest_v5.json \
  --output outputs/cold_pilot_seed0 --profile pilot --mode cold --seed 0
```

The second command verifies the pilot configuration and prints the launch plan.
Add `--execute` in the simulator environment to start training. After reviewing
pilot learning and throughput, run `--profile comparison` with a fresh output
directory for each seed. Warm runs additionally use `--mode actor_warm_start`
and `--actor-checkpoint`. Both conditions start fresh RL learners.

Use the initial checkpoint and scheduled checkpoints for deterministic
validation on all nine validation scenarios. Evaluate the final checkpoint on
all 21 test scenarios after completing the transition budget. Supply
`--wall-seconds 7200` to `scripts/eval_qflex_full_task.py` for the evaluation
ceiling. Validation measures progress, while final test uses the fixed endpoint.
Incomplete runs are reported separately.

Primary results give each test tree equal weight and report paired cold/warm
differences for all three learner seeds. Include per-tree and per-scenario
outcomes, returns, failures, online transitions, updates, runtime, and teacher
collection/fitting costs. This initial budget requires a pilot assessment of
learning. Any subsequent recipe change defines a new experiment version shared
by both conditions.

Qflex benchmark settings inform the optimizer and update schedule. The compact
network, short replay warmup, discount and transition budgets are task-specific
choices for this compute-bounded protocol. Their effectiveness is assessed by
the pilot. [Qflex training details](https://arxiv.org/html/2601.19707v1#A2)

## Reward and success

Approach progress uses signed fingertip proximity changes until the first
verified grasp. Transport progress uses signed apple-to-basket proximity changes
after verified detachment while the apple is held or released inside the basket.

| Term | Weight |
| --- | ---: |
| Approach progress | 1 |
| Transport progress | 2 |
| First verified grasp | 0.5 |
| Verified detachment | 2 |
| First carry | 1 |
| First release inside basket | 1 |
| Verified placement | 20 |
| Physical failure or episode deadline | −10 |

Milestones pay once per episode. Failure and deadline transitions suppress
progress and milestone credit. All reward terms are logged.

Success requires the specified apple to be grasped, detached, carried, released,
and physically supported and settled inside the basket. Evaluation reports
placement success, episode return, and failure reasons. Compare paired seeds
at equal online transition budgets and include teacher collection and fitting
in warm-start compute costs.

## Verification and licenses

Software tests cover reward accounting, replay, checkpoint handling, scene
integrity, reset bounds, and placement verification. Recorded native checks
cover scene loading, reward logging, collision termination, and terminal replay.
A positive native placement check is required before interpreting success rates.
Reward weights require validation for the selected training budget.

`PACKAGE_STATUS.json` lists supported interfaces and verification coverage.
`SOURCE_SHA256SUMS` records packaged file hashes. Bundled evidence is stored in
`cases/source` and `verification`. Source and license files accompany assets.
The Qflex implementation and Apache-2.0 license are in `third_party/qflex`.
