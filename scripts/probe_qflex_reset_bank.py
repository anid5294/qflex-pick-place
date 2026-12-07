"""Three representative native reset probes, no manipulation or training."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"harvest_rl"))
sys.path.insert(0,str(ROOT/"harvest_rl/harvest_rl/training"))
from qflex_reset_variation import load_bank, resolve_inputs, digest
from expand_qflex_training_practical import read,sha,dump


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--case-id")
    parser.add_argument("--scenario-id")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--batch-dir",default="plan/reset_variation_v4")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve();directory=root/args.batch_dir
    manifest=read(directory/"manifest_CANDIDATE.json")
    bank=load_bank(manifest,require_native=False)
    by_id={c["case_id"]:c for c in manifest["cases"]}
    if args.worker:
        from train_qflex_full_task import verify_native_case
        from probe_qflex_native_setup import worker
        case=by_id[args.case_id];verify_native_case(case)
        scenario=next(s for s in bank["cases"][args.case_id] if s["scenario_id"]==args.scenario_id)
        review,asset,seed=resolve_inputs(case,scenario)
        request=copy.deepcopy(case);request["reset_seed"]=seed
        worker(request,review,asset,args.output)
        return
    from harvest_rl.dense_runtime_review import competing_trials
    output=directory/"native_probes";output.mkdir(exist_ok=args.resume)
    probes=[]
    with Path(manifest["runtime_lock_path"]).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials() or subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
            raise RuntimeError("Competing simulator or GPU process; no launch")
        for split in ("train","validation","test"):
            rows=[s for c in manifest["cases"] if c["split"]==split for s in bank["cases"][c["case_id"]]]
            scenario=min(rows,key=lambda s:s["screen"]["minimum_hand_basket_gap_m"])
            path=output/split
            command=[sys.executable,"-B",str(Path(__file__).resolve()),"--root",str(root),"--batch-dir",args.batch_dir,"--worker",
                "--case-id",scenario["case_id"],"--scenario-id",scenario["scenario_id"],"--output",str(path)]
            reused=path.exists()
            if reused and not args.resume:
                raise FileExistsError("Preserve existing native output")
            if not reused:
                with (output/(split+".log")).open("x") as log:
                    child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:code=child.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL);child.wait()
                        raise RuntimeError("Representative reset probe timed out; no retry")
                if code:raise RuntimeError("Representative worker failed")
            setup=read(path/"RESULT.json")
            measured=read(path/"episode0000/reset_parameters.json")
            if (setup["status"]!="setup_passed_not_admitted" or setup["case_id"]!=scenario["case_id"]
                    or setup["reset_seed"]!=scenario["reset_seed"] or not setup["contacts_complete"]
                    or setup["safety_unsafe_collision"] or setup["safety_fallen"] or not setup["target_attached"]
                    or measured["scenario"]!=scenario):
                raise RuntimeError("Native reset evidence differs from requested scenario")
            evidence=path/"VARIATION_RESULT.json"
            if not evidence.exists():
                dump(evidence,dict(status="reset_variation_probe_passed",case_id=scenario["case_id"],split=split,
                    scenario_id=scenario["scenario_id"],scenario_sha256=digest(scenario),
                    measured_parameters_path=str(path/"episode0000/reset_parameters.json"),
                    measured_parameters_sha256=sha(path/"episode0000/reset_parameters.json"),
                    setup_result_path=str(path/"RESULT.json"),setup_result_sha256=sha(path/"RESULT.json"),
                    reused_existing_passed_setup=reused))
            probes.append(dict(split=split,path=str(evidence),sha256=sha(evidence)))
            print(json.dumps(dict(split=split,status="native_reset_variation_passed",scenario_id=scenario["scenario_id"])),flush=True)
    bank["native_probes"]=probes
    dump(directory/"bank.json",bank)
    manifest["reset_variation"]=dict(path=str(directory/"bank.json"),sha256=sha(directory/"bank.json"))
    manifest["reset_variation"]["runtime_sources"]={str(root/path):sha(root/path) for path in
        ("harvest_rl/harvest_rl/training/qflex_reset_variation.py",
         "harvest_rl/harvest_rl/training/dense_acquisition_env.py",
         "scripts/train_qflex_full_task.py","scripts/eval_qflex_full_task.py")}
    manifest["case_set_version"]="qflex_pick_place_cases_v4_reset_variation"
    load_bank(manifest)
    dump(directory/"comparison_manifest_v4.json",manifest)
    dump(directory/"RESULT.json",dict(status="reset_variation_bank_ready",scenario_counts={split:sum(len(bank["cases"][c["case_id"]]) for c in manifest["cases"] if c["split"]==split) for split in ("train","validation","test")},
        representative_native_probes=len(probes),all_variants_native_prevalidated=False,
        every_runtime_reset_checked=True,manifest_sha256=sha(directory/"comparison_manifest_v4.json")))


if __name__=="__main__":main()
