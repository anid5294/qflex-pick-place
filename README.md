# G1 apple harvesting

Train Qflex or PPO to pick a target apple and place it in a basket using the
simulated Unitree G1.

## Quick start

Run from the repository root on Linux with an NVIDIA GPU, Isaac Sim 4.5,
Isaac Lab 2.0.2, PyTorch and JAX. After accepting NVIDIA’s license, set
`OMNI_KIT_ACCEPT_EULA=YES`.

```sh
python scripts/prepare_cases.py --selection-policy fixed_budget_final --output outputs/scenes

manifest=outputs/scenes/plan/test_tree_expansion_v5/comparison_manifest_v5.json
run=outputs/qflex_cold_seed0

python scripts/run_qflex_experiment.py \
  --config configs/harvest_training/comparison_v1.json --manifest "$manifest" \
  --profile pilot --algorithm qflex --mode cold --seed 0 --output "$run" --execute

python scripts/eval_qflex_full_task.py --manifest "$manifest" \
  --binding "$run/binding.json" --checkpoint "$run/cold_or_warm_final.pkl" \
  --split validation --output "${run}_validation" --execute
```

Omit `--execute` for a dry run. Keep the same manifest and use fresh output
directories for each run.

For PPO, install the dependencies below first, then use `--algorithm ppo`,
a new run directory and `ppo_final.pt` as the checkpoint.

```sh
python -m pip install --no-deps --target outputs/ppo_deps -r configs/harvest_training/ppo-cpu.txt
export PYTHONPATH="$PWD/outputs/ppo_deps${PYTHONPATH:+:$PYTHONPATH}"
```

See [experiment configs](configs/harvest_training/), [Qflex license](third_party/qflex/LICENSE)
and [OrchardBench license](cases/ORCHARDBENCH_LICENSE).
