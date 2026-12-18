"""Materialize bundled cases at a new location while preserving original evidence."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "harvest_rl/harvest_rl/training"))
from qflex_comparison import canonical_sha256, load_manifest
from qflex_full_task import OBSERVATION_CONTRACT, REWARD_CONTRACT
from qflex_reset_variation import load_bank, digest
from train_qflex_full_task import verify_native_case

MANIFEST = "plan/test_tree_expansion_v5/comparison_manifest_v5.json"
BANK = "plan/test_tree_expansion_v5/bank.json"


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def derive(output, *, selection_policy=None):
    """Derive path-bound documents from checksum-verified originals."""
    source = ROOT / "cases/source"
    expected = json.loads((ROOT / "cases/SOURCE_HASHES.json").read_text())
    original = {}
    for name, checksum in expected.items():
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Bundled source changed: " + name)
        original[name] = data
    documents = {name: json.loads(data) for name, data in original.items()
                 if name.endswith(".json")}
    source_manifest = documents[MANIFEST]
    source_root = str(PurePosixPath(source_manifest["reset_variation"]["path"]).parents[2]) + "/"
    if hashlib.sha256(original[BANK]).hexdigest() != source_manifest["reset_variation"]["sha256"]:
        raise ValueError("Original reset bank changed")
    runtime = source_manifest["reset_variation"]["runtime_sources"]
    path_map = {}
    hash_map = {}
    for old_path, checksum in runtime.items():
        local = ROOT / old_path.removeprefix(source_root)
        actual = hashlib.sha256(local.read_bytes()).hexdigest()
        if local.name not in ("train_qflex_full_task.py", "eval_qflex_full_task.py") and actual != checksum:
            raise ValueError("Physical reset source changed: " + str(local))
        path_map[old_path] = str(local)
        hash_map[checksum] = actual

    def rewrite(value):
        if isinstance(value, dict):
            return {rewrite(key): rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, str):
            if value in path_map:
                return path_map[value]
            if value in hash_map:
                return hash_map[value]
            return value.replace(source_root, str(output) + "/")
        return value

    # Recompute file and canonical case/scenario digests until dependent documents
    # agree. Every pass starts from the immutable original, so mappings cannot drift.
    previous = None
    for iteration in range(64):
        derived = {name: rewrite(value) for name, value in documents.items()}
        manifest = derived[MANIFEST]
        if selection_policy is not None:
            manifest["selection_policy"] = selection_policy
        manifest["runtime_lock_path"] = str(output / ".simulation.lock")
        manifest["task_sha256"] = canonical_sha256(dict(
            observation=OBSERVATION_CONTRACT, reward=REWARD_CONTRACT,
            action_dim=14, controller="qflex_only", success="named_mounted_target_deposit_v1"))
        for old, new in zip(source_manifest["cases"], manifest["cases"]):
            hash_map[digest(old)] = digest(new)
        for cid, scenarios in documents[BANK]["cases"].items():
            for old, new in zip(scenarios, derived[BANK]["cases"][cid]):
                hash_map[digest(old)] = digest(new)
        serialized = {name: encoded(value) for name, value in derived.items()}
        for name, data in serialized.items():
            hash_map[expected[name]] = hashlib.sha256(data).hexdigest()
        if serialized == previous:
            break
        previous = serialized
    else:
        raise ValueError("Relocation digests did not converge")
    return original, serialized


def verify_curriculum_relocation(manifest, bank):
    """Only translate native screen parents for an exact v5 relocation."""
    root = Path(manifest["reset_variation"]["path"]).parents[2]
    _, documents = derive(root, selection_policy="fixed_budget_final")
    if manifest != json.loads(documents[MANIFEST]) or bank != json.loads(documents[BANK]):
        raise ValueError("Expected an exact fixed-budget relocation of the bundled scenes")


def relocate(output, *, selection_policy=None):
    original, serialized = derive(output, selection_policy=selection_policy)
    expected = json.loads((ROOT / "cases/SOURCE_HASHES.json").read_text())
    source_manifest = json.loads(original[MANIFEST])
    for name, data in original.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(serialized.get(name, data))
    manifest = load_manifest(output / MANIFEST)
    for case in manifest["cases"]:
        verify_native_case(case)
    bank = load_bank(manifest)
    report = dict(
        schema="qflex_case_relocation_v1",
        original_source_hashes=str(ROOT / "cases/SOURCE_HASHES.json"),
        original_manifest_sha256=expected[MANIFEST],
        relocated_manifest_sha256=hashlib.sha256((output / MANIFEST).read_bytes()).hexdigest(),
        original_case_count=len(source_manifest["cases"]),
        relocated_case_count=len(manifest["cases"]),
        scenarios=sum(len(rows) for rows in bank["cases"].values()),
        original_evidence_preserved=True,
        relocation_is_new_native_evidence=False,
        reward_contract=REWARD_CONTRACT)
    (output / "RELOCATION.json").write_bytes(encoded(report))
    return output / MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for relocated assets, evidence and manifest")
    parser.add_argument("--selection-policy", choices=("validation_best", "fixed_final", "fixed_budget_final"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Output must be a new directory: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        manifest = relocate(output, selection_policy=args.selection_policy)
    except BaseException:
        # Only the new directory created by this invocation is removed.
        shutil.rmtree(output)
        raise
    print(manifest)


if __name__ == "__main__":
    main()
