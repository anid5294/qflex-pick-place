# G1 apple harvesting

Train and evaluate Qflex or PPO on a simulated, fixed-base Unitree G1.
The policy controls the left arm and hand. Success requires picking the target
apple, releasing it into the basket and letting it settle. Robot assets, trees
and reset scenarios are included.

## Check the setup without a simulator

Run from the repository root. Use a separate Python 3.12 environment for the
CPU dependencies so they don't replace packages in Isaac Lab.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/harvest_training/qflex-cpu.txt
.venv/bin/python scripts/prepare_cases.py --selection-policy fixed_budget_final --output outputs/scenes

manifest=outputs/scenes/plan/test_tree_expansion_v5/comparison_manifest_v5.json
algorithm=qflex
checkpoint=cold_or_warm_final.pkl
run=outputs/qflex_cold_seed0
.venv/bin/python scripts/run_qflex_experiment.py \
  --config configs/harvest_training/comparison_v1.json --manifest "$manifest" \
  --profile pilot --algorithm "$algorithm" --mode cold --seed 0 --output "$run"
```

Look for `"status": "preflight_pass"`. This validates the plan without starting
training. Scene preparation needs a new directory. Reuse the printed manifest
for both policies and regenerate it if you move the checkout.

## Train and evaluate

Use Linux, an NVIDIA GPU and an Isaac Lab 2.0.2 environment with Isaac Sim 4.5,
PyTorch and compatible JAX dependencies. After accepting NVIDIA's license,
set `OMNI_KIT_ACCEPT_EULA=YES`.

The cold pilot starts from scratch and runs for 2,048 controls. Use a fresh
output directory for each run.

**PPO only:** install the extra dependencies and switch the run settings.
Skip this block for Qflex.

```sh
algorithm=ppo
checkpoint=ppo_final.pt
run=outputs/ppo_cold_seed0
python -m pip install --no-deps --target outputs/ppo_deps -r configs/harvest_training/ppo-cpu.txt
export PYTHONPATH="$PWD/outputs/ppo_deps${PYTHONPATH:+:$PYTHONPATH}"
```

Run the pilot with Isaac Lab's Python and the shell variables from setup.

```sh
python scripts/run_qflex_experiment.py \
  --config configs/harvest_training/comparison_v1.json --manifest "$manifest" \
  --profile pilot --algorithm "$algorithm" --mode cold --seed 0 --output "$run" --execute
```

After training, validate the final checkpoint on nine fixed starts.

```sh
python scripts/eval_qflex_full_task.py --manifest "$manifest" \
  --binding "$run/binding.json" --checkpoint "$run/$checkpoint" \
  --split validation --output "${run}_validation" --execute
```

Open `${run}_validation/RESULT.json` for individual outcomes and
`tree_balanced_success_rate`, the mean of the placement success rates across
validation trees. Keep the original manifest and source revision for evaluation.

See [experiment configs](configs/harvest_training/), [Qflex license](third_party/qflex/LICENSE)
and [OrchardBench license](cases/ORCHARDBENCH_LICENSE).
