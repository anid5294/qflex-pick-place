"""Frozen checkpoint probe on reserved training starts. This is not scored validation."""
import argparse
import fcntl
import json
from pathlib import Path
from train_qflex_full_task import ROOT, file_sha256, verify_native_case
from qflex_comparison import canonical_sha256, load_manifest
from qflex_reset_variation import load_bank, resolve_inputs
from grasp_curriculum import pilot_binding, formation_checkpoints


def probe(args, manifest):
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex
    from harvest_rl.training.full_task_ppo import FullTaskPPO
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from harvest_rl.training.qflex_full_task import collect_episode
    from screen_grasp_curriculum import geometry, eligible

    bank = load_bank(manifest)
    proofs = json.loads(args.bank.read_text())['rows']
    cases = {c['case_id']:c for c in manifest['cases'] if c['split']=='train'}
    frozen = []
    common = None
    torch.set_num_threads(1)
    for name,cls in [('ppo',FullTaskPPO),('qflex',AcquisitionQflex)]:
        root = args.runs/name
        binding = json.loads((root/'binding.json').read_text())
        expected = dict(binding)
        pilot_binding(expected,args.bank,manifest,bank,file_sha256(ROOT/'scripts/screen_grasp_curriculum.py'),
                      binding['curriculum']['bank_sha256'])
        if (expected!=binding or binding['mode']!='cold' or binding.get('algorithm','qflex')!=name
                or file_sha256(ROOT/'harvest_rl/harvest_rl/training/qflex_full_task.py')!=binding['reward_sha256']
                or binding['runner_sha256']!=file_sha256(ROOT/'scripts/train_qflex_full_task.py')):
            raise ValueError('Run provenance mismatch')
        signature = [binding[k] for k in ('curriculum','training_scenario_ids','schedule_seed','manifest_sha256')]
        signature.extend([binding.get('objective', 'full_task'), binding['observation_contract'],
                          binding['episode_limit_controls']])
        signature.extend([binding['transition_budget'],binding['experiment_sha256'],binding['reward_contract']])
        if common is not None and common!=signature:
            raise ValueError('Unpaired curriculum')
        common = signature
        result = json.loads((root/'RESULT.json').read_text())
        if result['status']!='bounded_collection_complete' or result['transitions']!=binding['transition_budget']:
            raise ValueError('Incomplete pilot')
        for n in formation_checkpoints(binding['transition_budget']):
            row = next(x for x in result['checkpoints'] if x['transitions']==n)
            checkpoint = Path(row['path']).resolve()
            if checkpoint.parent!=root.resolve() or file_sha256(checkpoint)!=row['sha256']:
                raise ValueError('Checkpoint mismatch')
            learner = cls.load(checkpoint)
            if learner.updates!=row['updates'] or canonical_sha256(learner.config)!=binding[name+'_config_sha256']:
                raise ValueError('Unexpected learner')
            frozen.append((name,n,learner,row))

    app = AppLauncher(headless=True,device="cpu",enable_cameras=False,
                      kit_args=f"--portable-root {args.output}/kit --/log/file={args.output}/kit.log").app
    try:
        for name,n,learner,row in frozen:
            out = args.output/f'{name}_{n}'
            out.mkdir()
            outcomes = []
            for i,sid in enumerate(common[0]['reserved']):
                proof = next(x for x in proofs if x['scenario']==sid and x['passed'])
                case = cases[proof['case_id']]
                verify_native_case(case)
                s = next(x for x in bank['cases'][case['case_id']] if x['scenario_id']==sid)
                review,asset,seed = resolve_inputs(case,s)
                initial = review['initial_case']
                initial['joint_positions'].update(proof['joints'])
                req = dict(case_id=case['case_id'],scenario=s,reset_seed=seed,
                           curriculum_stage='formation',joint_override=proof['joints'])
                (out/f'case{i:04d}_request.json').write_text(json.dumps(req,indent=2))
                handle = open_dense_episode(review,asset,out,i,case['admission']['receipt_sha256'],
                                            initial_case=initial,reset_seed=seed,max_task_seconds=30.)
                try:
                    metrics = geometry(handle.env)
                    if (str(handle.env.active_target_id)!=case['target_id'] or handle.reset_seed!=seed
                            or not eligible('formation',dict(metrics,touch=proof['touch']))
                            or any(abs(v-proof['gap_mm'][k])>.1 for k,v in metrics['gap_mm'].items())):
                        raise ValueError('Reserved pose not reproduced')
                    outcome = collect_episode(handle,learner,review,asset,out/f'case{i:04d}_{name}.jsonl',
                                              deterministic=True,task_limit_controls=900,collection_limit_controls=180)
                    outcomes.append(dict(case_id=case['case_id'],scenario_id=sid,tree_id=case['tree_id'],**outcome))
                finally:
                    handle.close()
            if learner.updates!=row['updates'] or file_sha256(row['path'])!=row['sha256']:
                raise RuntimeError('Frozen state changed')
            (out/'RESULT.json').write_text(json.dumps(dict(split='reserved_training',transitions=n,
                    training_reward_contract=common[-1],evaluation_reward_version='v3',
                    checksum=row['sha256'],cap=180,outcomes=outcomes),indent=2))
            print(name,n,'complete',flush=True)
    finally:
        app.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','runs','bank','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    from harvest_rl.dense_runtime_review import competing_trials
    with Path(manifest['runtime_lock_path']).open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials():
            raise RuntimeError('Competing simulator')
        args.output.mkdir()
        probe(args,manifest)
