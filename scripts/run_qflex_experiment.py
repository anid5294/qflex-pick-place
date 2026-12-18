"""Validate and launch a versioned cold or actor-initialized training profile."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from train_qflex_full_task import file_sha256, frozen_config, frozen_ppo_config, preflight, scheduled_updates
from qflex_comparison import canonical_sha256
from qflex_reset_variation import load_bank

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/harvest_training/comparison_v1.json"


def build_plan(config_path, manifest_path, output, *, profile, mode, seed,
               actor_checkpoint=None, algorithm="qflex", formation_bank=None, backoff_bank=None,
               objective="full_task", reward_version="v3"):
    config_path, manifest_path, output = map(lambda path: Path(path).resolve(),
                                             (config_path, manifest_path, output))
    config = json.loads(config_path.read_text())
    if config["schema"] != "qflex_experiment_v1" or config["worlds"] != 1:
        raise ValueError("Unsupported experiment configuration")
    if config["optimizer"] != dict(algorithm="adam", learning_rate=.0003, batch_size=32):
        raise ValueError("Experiment optimizer differs from the shared learner")
    settings = config["profiles"][profile]
    if seed not in settings["learner_seeds"]:
        raise ValueError("Seed is outside the selected profile")
    pair = next(pair for pair in config["seed_pairs"] if pair["learner_seed"] == seed)
    learner = dict(config["learner"], seed=seed)
    contract = learner["contract_name"]
    if canonical_sha256(learner) != canonical_sha256(frozen_config(seed, contract)):
        raise ValueError("Experiment learner differs from the shared trainer")
    if settings["episodes"] < settings["transition_budget"]:
        raise ValueError("Episode schedule cannot cover single-control failures")
    options = dict(config["training"], seed=seed, schedule_seed=pair["schedule_seed"],
        episodes=settings["episodes"], transition_budget=settings["transition_budget"],
        wall_seconds=settings["wall_seconds"], checkpoint_every=settings["checkpoint_every"],
        experiment_sha256=file_sha256(config_path), experiment_profile=profile)
    if algorithm == "ppo":
        learner = frozen_ppo_config(seed, contract)
        rollout_steps = learner["rollout_steps"]
        options.update(update_interval=rollout_steps, learning_starts=rollout_steps)
    elif "qflex_critic_guard" in config:
        options["critic_guard"] = config["qflex_critic_guard"]
    if algorithm == "qflex" and "qflex_random_steps" in config:
        options["random_steps"] = config["qflex_random_steps"]
    if backoff_bank is not None:
        options.update(backoff_bank=str(Path(backoff_bank).resolve()),
                       backoff_sha256=file_sha256(backoff_bank))
    if formation_bank is not None:
        options.update(formation_bank=str(Path(formation_bank).resolve()),
                       formation_sha256=file_sha256(formation_bank))
    if ("formation_bank_sha256" in config and
            options.get("formation_sha256") != config["formation_bank_sha256"]):
        raise ValueError("This pilot requires the original screened formation bank")
    for key, value in (("objective",objective), ("reward_version",reward_version)):
        if key in options and options[key] != value:
            raise ValueError("Training option disagrees with the experiment configuration: " + key)
    options["observation_contract"] = contract
    options["algorithm"] = algorithm
    options["objective"] = objective
    options["reward_version"] = reward_version
    manifest, binding, _ = preflight(manifest_path, mode=mode,
                                    actor_checkpoint=actor_checkpoint, **options)
    if manifest.get("selection_policy") != config["selection_policy"]:
        raise ValueError("Prepare scenes with --selection-policy " + config["selection_policy"])
    bank = load_bank(manifest)
    if bank is None:
        raise ValueError("Experiment requires the frozen reset scenarios")
    for split in ("validation", "test"):
        count = sum(len(bank["cases"][case["case_id"]])
                    for case in manifest["cases"] if case["split"] == split)
        if count != config["evaluation"][split + "_scenarios"]:
            raise ValueError("Unexpected " + split + " scenario count")
    physical_limit = binding.get("physical_limit_controls", config["training"]["episode_limit_controls"])
    for case in manifest["cases"]:
        review = json.loads(Path(case["native"]["review_path"]).read_text())
        if review["bounds"]["per_pick_steps"] < physical_limit:
            raise ValueError("Case task clock is shorter than the experiment deadline")
    command = [sys.executable, "-B", str(ROOT / "scripts/train_qflex_full_task.py"),
               "--manifest", str(manifest_path), "--output", str(output), "--mode", mode]
    for name, value in options.items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    if actor_checkpoint is not None:
        command.extend(["--actor-checkpoint", str(Path(actor_checkpoint).resolve())])
    expected_updates = len(scheduled_updates(options))
    return dict(status="preflight_pass", profile=profile, mode=mode, seed=seed,
        algorithm=algorithm, learner=learner, objective=objective, reward_version=reward_version,
        curriculum=options.get("curriculum"), shared_protocol_sha256=binding.get("shared_protocol_sha256"),
        actor_sha256=file_sha256(actor_checkpoint) if actor_checkpoint is not None else None,
        schedule_seed=pair["schedule_seed"], experiment_sha256=file_sha256(config_path),
        carry_rule=binding["carry_rule"], carry_sources=binding["carry_sources"],
        basket_verifier_sha256=binding["basket_verifier_sha256"],
        native_telemetry_sha256=binding["native_telemetry_sha256"],
        manifest_sha256=binding["manifest_sha256"], binding_sha256=canonical_sha256(binding),
        transitions=settings["transition_budget"], wall_seconds=settings["wall_seconds"],
        expected_updates=expected_updates, random_steps=options.get("random_steps", 0),
        validation_transitions=settings["validation_transitions"],
        final_test=settings["final_test"], evaluation=config["evaluation"],
        output=str(output), command=command), config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("pilot", "comparison"), default="pilot")
    parser.add_argument("--mode", choices=("cold", "actor_warm_start"), default="cold")
    parser.add_argument("--algorithm", choices=("qflex", "ppo"), default="qflex")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument("--backoff-bank", type=Path)
    parser.add_argument("--formation-bank", type=Path)
    parser.add_argument("--reward-version", choices=("v3", "v4"), default="v3",
                        help="Training reward only. Frozen evaluation always uses v3.")
    parser.add_argument("--objective", choices=("full_task", "acquisition_v1", "retention_v1"), default="full_task",
                        help="Formation pilots end on first verified grasp or five consecutive held controls")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan, config = build_plan(args.config, args.manifest, args.output,
        profile=args.profile, mode=args.mode, seed=args.seed, actor_checkpoint=args.actor_checkpoint,
        algorithm=args.algorithm, objective=args.objective, reward_version=args.reward_version,
        formation_bank=args.formation_bank, backoff_bank=args.backoff_bank)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    output = Path(plan["output"])
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = output.with_name(output.name + ".experiment.json")
    with snapshot.open("x") as stream:
        json.dump(dict(plan=plan, configuration=config), stream, indent=2)
        stream.write("\n")
    return subprocess.run(plan["command"] + ["--execute"], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
