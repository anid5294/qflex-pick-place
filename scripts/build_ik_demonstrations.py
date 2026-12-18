"""Convert completed IK-teacher collector runs into one shared demonstration file.

CPU only. Each run directory holds the native collector trace
(``reference_qflex.jsonl``) and its ``request.json``/``RESULT.json``. Only
training-split cases are admitted. Observations must already match the declared
contract; nothing is padded or synthesized.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harvest_rl"))

from harvest_rl.training.ik_demonstrations import CONTRACT_DIMS, combine, episode_from_trace, sha256


def identity(run):
    request = json.loads((run / "request.json").read_text())
    result = json.loads((run / "RESULT.json").read_text()) if (run / "RESULT.json").is_file() else {}
    scenario = request["scenario"]
    scenario_id = scenario["scenario_id"] if isinstance(scenario, dict) else scenario
    screen = request.get("screen") or result.get("setup") or {}
    outcome = result.get("outcome", {})
    final = result.get("final", {})
    teacher = run / "ik_teacher.py"
    return dict(case_id=request["case_id"], scenario_id=scenario_id, tree=screen.get("tree"),
                target_id=request.get("target_id", screen.get("fruit")),
                teacher_sha256=sha256(teacher) if teacher.is_file() else request.get("teacher_sha256"),
                teacher_stop_reason=outcome.get("stop_reason") or final.get("reason"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="Case manifest used for the split check")
    p.add_argument("--contract", choices=sorted(CONTRACT_DIMS), required=True)
    p.add_argument("--run", type=Path, action="append", required=True, help="Collector run directory")
    p.add_argument("--reserved", type=Path,
                   help="JSON list of curriculum-reserved scenario IDs (from end_to_end_binding)")
    p.add_argument("--collection-seconds", type=float, help="Measured simulator time for these runs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    splits = {c["case_id"]: c["split"] for c in json.loads(args.manifest.read_text())["cases"]}
    reserved = set(json.loads(args.reserved.read_text())) if args.reserved else None
    episodes = []
    for run in args.run:
        ident = identity(run)
        split = splits.get(ident["case_id"])
        if split != "train":
            raise ValueError(f"{run}: case {ident['case_id']} is {split}; only training scenes are admissible")
        if reserved is not None and ident["scenario_id"] in reserved:
            raise ValueError(f"{run}: scenario {ident['scenario_id']} is reserved")
        if not ident["tree"] or not ident["target_id"] or not ident["teacher_sha256"]:
            raise ValueError(f"{run}: missing tree, target or teacher identity")
        episodes.append(episode_from_trace(run / "reference_qflex.jsonl", episode_id=run.name, split=split,
                                           contract=args.contract, reservation_checked=reserved is not None,
                                           **ident))
    timed = [r / "collection_seconds.json" for r in args.run]
    seconds = args.collection_seconds
    if seconds is None and all(t.is_file() for t in timed):
        seconds = sum(json.loads(t.read_text())["seconds"] for t in timed)
    demos = combine(episodes, contract=args.contract, sources=[str(r) for r in args.run],
                    collection=dict(episodes=len(episodes), controls=sum(s["controls"] for s, _ in episodes),
                                    simulator_seconds=seconds,
                                    manifest_sha256=sha256(args.manifest)))
    digest = demos.save(args.output)
    print(json.dumps(dict(output=str(args.output), sha256=digest, rows=len(demos.actions),
                          episodes=[{k: e[k] for k in ("episode_id", "scenario_id", "controls", "termination")}
                                    for e in demos.meta["episodes"]]), indent=2))



if __name__ == "__main__":
    main()
