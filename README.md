# Qflex orchard pick and place

Shared cold and IK actor warm-start experiment scaffold. One fixed-base G1 controls
its seven left-arm and seven left-hand joints from reset through verified target
apple placement in the mounted basket.

The repository supports actor development and software validation. A native collision-path smoke passed for reward v2 and
the final-sample collector. Four controls ended on a recorded collision with zero
placements and zero updates. The saved replay matches the measured terminal
observation. Before scored training, verify a representative positive physical
deposit. The collector records measured
terminal next observations and their terminal masks. CPU regressions cover
success, collision, deadline, budget cutoff and unavailable basket verification. Reward weights are provisional.

## CPU checks

Use Python 3.12 and a private environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/harvest_training/qflex-cpu.txt
JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests
```

Native collection requires the established private Linux Isaac Lab v2.0.2 /
Isaac Sim 4.5 environment with compatible JAX dependencies. The CPU environment
above runs software checks. Native setup additionally requires Torch and the
Isaac SDK. Preserve the host's existing simulator lock and resource ownership.

## Frozen cases

The original v5 manifest and bank are in cases/. They define nine training
targets on three trees, three validation targets on two trees, and three test
targets on three trees. There are 27 training, nine validation and 21 test reset
scenarios. The test trees each contribute one target and seven resets.

G1, apple and all selected tree scenes are included alongside admission receipts,
reach checks, native reset evidence and reset scenarios. cases/source preserves
247 original files verified against Songkhla checksums in cases/SOURCE_HASHES.json.
The original evidence includes historical absolute paths as provenance.

Materialize a working copy after extracting or moving the checkout. The output
must be a new directory. Its assets, receipts, scenario bindings and runtime
sources resolve locally. Relocation updates dependent hashes and records its
original manifest digest in RELOCATION.json. Physical scene parameters and
outcomes are carried over from the original evidence.

```sh
python scripts/prepare_cases.py --output outputs/cases_v2
```

The command verifies source evidence, bank bytes and physical reset code, then
binds the manifest to this checkout and reward v2. Use the printed manifest path
in training, evaluation and actor checks. Rerun into a new output directory after
moving the checkout. Native collection requires a Linux host with an NVIDIA GPU
supported by Isaac Sim and the matching Isaac SDK installation.

## Warm actor

Use scripts/train_qflex_full_task.py:frozen_config. The interface is 86 measured
observations and 14 bounded commands before the arm governor. The recipe uses
two 64-unit layers, four flow steps, two inner Q-guidance steps and gamma 0.999.
Teacher collection and fitting use training scenarios only. Save a trusted local
AcquisitionQflex checkpoint. Warm initialization copies the flow/reference actors
and normalization state into a fresh RL learner.

```sh
JAX_PLATFORMS=cpu PYTHONPATH=harvest_rl .venv/bin/python scripts/check_qflex_warm_handoff.py \
  --manifest outputs/cases_v2/plan/test_tree_expansion_v5/comparison_manifest_v5.json --checkpoint /path/to/trusted_actor.pkl
```

Use the same bound manifest, learner seeds, schedule seeds, transition allowance,
update interval, episode deadline, checkpoint selection and failure policy for
both conditions. Use task_failures_within_budget_v1 for ordinary policy failures.
Train/eval entry points default to preflight. Inspect their --help before
declaring final experiment budgets. Report verified placement, return, failure
reasons, simulator transitions, elapsed time and teacher collection/fitting cost.

## Reward v2

Signed approach proximity progress is active until first verified grasp.
Verified detached transport progress has weight two. Grasp/detach/carry/release
milestones pay once at 0.5/2/1/1. Release requires carry and basket containment.
Verified placement pays 20. Physical failure or deadline pays -10 and suppresses
positive progress/milestone credit on that transition. Every term is logged.
Terminal replay records include the measured 86-value next observation.
Final-sample observation construction reads telemetry without generating another
policy action or stepping the simulator. Unavailable basket support is explicitly
unverified for early safety stops.

## Provenance

PACKAGE_STATUS.json identifies the original source revision and known limits.
SOURCE_SHA256SUMS records packaged file bytes. third_party/qflex contains the
official source at its recorded commit and its Apache-2.0 license. Asset source
and license files are retained alongside assets. cases/ORCHARDBENCH_LICENSE
records the tree generator license. Publishing and redistribution
should follow those source terms.

## Native verification

verification/native_reward_v2 contains the corrected run's transitions,
checkpoint, raw contacts and audit, together with prior startup/fault records.
The smoke exposed and corrected missing initial task-decision handling before
contact calibration. Faults are now captured before Kit shutdown.
All 68 packaged software tests pass. A positive native deposit remains pending.

After accepting NVIDIA's license, native launch may use
OMNI_KIT_ACCEPT_EULA=YES. Use a compatible private simulator environment.
