"""Collect training-only IK-teacher episodes under a declared policy observation contract.

Dry run by default (prints one request per scenario). ``--execute`` runs one
scenario per process on the authorized simulator host with the same locks and checks as check_ik_teacher.
The teacher acts from measured simulator state; the contract only selects the
observation the native collector records (and, for 106/114/121, the same
native finger-brush setting RL training uses). Convert the finished runs with
build_ik_demonstrations.py. No actor fitting or RL updates happen here.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time

from train_qflex_full_task import input_size
from check_ik_teacher import prepare, run
from harvest_rl.dense_runtime_review import competing_trials


def contract_teacher(contract):
    """Point check_ik_teacher.run at a PlacementTeacher that records the declared contract."""
    import harvest_rl.training.ik_teacher as module
    base = getattr(module, "_UNMODIFIED_TEACHER", module.PlacementTeacher)
    module._UNMODIFIED_TEACHER = base
    module.PlacementTeacher = type("ContractTeacher", (base,), dict(config={"obs_dim": input_size(contract)}))
    return module.PlacementTeacher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--contract", required=True, help="Policy observation contract, e.g. harvest_stability_121_v1")
    p.add_argument("--scenario", action="append", required=True, help="Nonreserved training formation scenario")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--shared-lock", type=Path, help="Existing host simulator lock, required for execution")
    args = p.parse_args()
    input_size(args.contract)
    prepared = [(sid, *prepare(args.manifest, sid)) for sid in args.scenario]
    if not args.execute:
        print(json.dumps([dict(r[-1], contract=args.contract) for r in prepared], indent=2, default=str))
        return
    if args.shared_lock is None:
        p.error("--execute requires --shared-lock")
    if len(prepared) != 1:
        p.error("--execute runs one scenario per process; Isaac Kit cannot relaunch in-process")
    contract_teacher(args.contract)
    root = args.output_root.resolve()
    root.mkdir(exist_ok=True)
    with ExitStack() as stack:
        manifest = prepared[0][1]
        for path, mode in ((args.shared_lock, "r"), (Path(manifest["runtime_lock_path"]), "a")):
            handle = stack.enter_context(path.open(mode))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials() or subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
            raise RuntimeError("Competing simulation or GPU activity")
        for sid, _, case, review, asset, request in prepared:
            if shutil.disk_usage(root).free <= 10 * 1024**3:
                raise RuntimeError("Less than the previous launcher's 10 GiB disk margin")
            output = root / sid
            output.mkdir(exist_ok=False)
            request = dict(request, observation_contract=args.contract)
            (output / "request.json").write_text(json.dumps(request, indent=2))
            start = time.monotonic()
            run(case, review, asset, request, output)
            (output / "collection_seconds.json").write_text(json.dumps(
                dict(scenario=sid, seconds=time.monotonic() - start), indent=2))


if __name__ == "__main__":
    main()
