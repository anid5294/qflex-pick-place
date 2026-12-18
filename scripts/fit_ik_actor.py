"""Fit a PPO or Qflex actor to shared IK-teacher demonstrations. CPU only, no simulator, no RL.

The output is an ordinary learner checkpoint with fresh critics, no RL history
and zero counters, plus a ``.fit.json`` provenance sidecar. Pass it to a
training entry point with ``--mode actor_warm_start --actor-checkpoint``.
Calibrated Qflex uses the seed’s original reference weights and measures
normalization statistics on the selected demonstration observations.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harvest_rl"))
sys.path.insert(0, str(ROOT / "harvest_rl/harvest_rl/training"))

from train_qflex_full_task import frozen_config, frozen_ppo_config


def learner_config(args, contract):
    config = (frozen_ppo_config if args.algorithm == "ppo" else frozen_config)(args.seed, contract)
    for key in ("hidden_sizes", "flow_steps", "gradient_steps", "gamma"):
        value = getattr(args, key)
        if value is not None:
            if key in ("flow_steps", "gradient_steps") and args.algorithm == "ppo":
                raise ValueError(f"--{key.replace('_', '-')} applies to Qflex only")
            config[key] = tuple(value) if key == "hidden_sizes" else value
    return config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demonstrations", type=Path, required=True)
    p.add_argument("--algorithm", choices=["ppo", "qflex"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eligibility", choices=["placement_success", "all"], default="placement_success")
    p.add_argument("--steps", type=int, required=True, help="Gradient steps")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--reference", choices=["fresh", "mean", "calibrated", "mean_endpoint"], default="calibrated",
                   help="Qflex reference Gaussian: calibrate normalization, reproduce fresh state, or fit its mean with a calibrated log-std anchor. mean_endpoint also fits the deployed flow action")
    p.add_argument("--hidden-sizes", type=int, nargs="+")
    p.add_argument("--flow-steps", type=int)
    p.add_argument("--gradient-steps", type=int)
    p.add_argument("--gamma", type=float)
    p.add_argument("--allow-unchecked-reservation", action="store_true",
                   help="Admit demonstrations whose scenarios were not checked against curriculum reservations")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.steps < 1 or args.batch_size < 2 or not args.learning_rate > 0:
        p.error("Invalid fitting budget")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from harvest_rl.training.ik_demonstrations import Demonstrations
    from harvest_rl.training.actor_warm_start import fit_and_save
    contract = Demonstrations.load(args.demonstrations).contract
    sidecar = fit_and_save(args.algorithm, learner_config(args, contract), args.demonstrations, args.output,
                           eligibility=args.eligibility, steps=args.steps, batch_size=args.batch_size,
                           learning_rate=args.learning_rate, seed=args.seed, reference=args.reference,
                           allow_unchecked_reservation=args.allow_unchecked_reservation)
    print(json.dumps({k: sidecar[k] for k in ("algorithm", "observation_contract", "checkpoint_sha256",
                                              "selection", "fit", "costs")}, indent=2))


if __name__ == "__main__":
    main()
