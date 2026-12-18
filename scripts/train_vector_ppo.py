"""Cold or IK-actor-warm PPO acquisition and controlled detachment. Use with the locked isolated dense-runtime launcher.

--mode actor_warm_start --actor-checkpoint imports an IK-fitted actor mean
(fit_ik_actor.py) into the fresh learner before the first transition, verified
by actor_warm_start.initialize. No demonstration replay or teacher actions in RL.
"""
import argparse
import dataclasses
import fcntl
import json
import hashlib
import shutil
import time
from pathlib import Path

from train_qflex_full_task import ROOT, verify_native_case, frozen_ppo_config
from qflex_comparison import load_manifest
from qflex_reset_variation import load_bank, resolve_inputs
from prepare_cases import verify_curriculum_relocation
from grasp_curriculum import end_to_end_binding, balanced
from harvest_rl.dense_runtime_review import competing_trials


def schedule(pool, seed, updates, downstream):
    if not downstream:
        return [(row, False) for row in balanced(pool, seed, updates)]
    # Independently balance both tasks so rehearsal never aliases specific apples.
    training = iter(balanced(pool, seed, updates - updates//4))
    rehearsal = iter(balanced(pool, seed+1, updates//4))
    return [(next(rehearsal), False) if i%4 == 0 else (next(training), True)
            for i in range(1, updates+1)]


def stop_reason(baseline, current, batches):
    if current['controlled']:
        return None
    if current['grasps'] * 2 < baseline['grasps']:
        return 'acquisition_regression'
    recent = [r for r in batches if r['objective']=='controlled_detach_v1'][-6:]
    if current['gripped_breaks'] <= baseline['gripped_breaks'] and not any(
            x['controlled'] for x in recent):
        return 'no_downstream_progress'
    return None


def continuous_gate(panel):
    """Minimum development evidence to spend another training block."""
    if (len(panel) != 6 or len({(r['tree'],r['fruit']) for r in panel}) != 6 or
            any(not r['deterministic'] or r['completed'] != 2 or r['censored'] or
                r['objective'] != 'controlled_detach_v1' for r in panel)):
        raise ValueError("Incomplete deterministic detachment panel")
    return (sum(r['grasps'] for r in panel) >= 10 and
            len({r['tree'] for r in panel if r['controlled']}) >= 2)


def run(args, manifest, out):
    import torch
    import harvest_rl
    from isaaclab.app import AppLauncher
    torch.set_num_threads(1)
    bank = load_bank(manifest)
    verify_curriculum_relocation(manifest, bank)
    spec = dict(schedule_seed=1000, episode_budget=10)
    end_to_end_binding(spec, manifest, bank, ROOT/'configs/harvest_training/end_to_end_v1')
    curriculum = spec['curriculum']
    downstream = args.acquisition_checkpoint is not None
    continuous = args.window_updates > 1
    rows = schedule(curriculum['pools']['formation'], spec['schedule_seed'],
                    args.updates//args.window_updates, downstream)
    if args.interleave:
        rows = [(r,True) for r in balanced(curriculum['pools']['formation'],spec['schedule_seed'],len(rows))]
    app = AppLauncher(headless=True, device='cuda:0', enable_cameras=False,
        kit_args=f"--portable-root {out}/kit --/log/file={out}/kit.log").app
    try:
        # Staged runs carry hash-checked overlays beside this entry point.
        directory = Path(__file__).resolve().parent
        if directory != ROOT/'scripts':
            harvest_rl.__path__.insert(0, str(directory))
            import harvest_rl.training as training
            training.__path__ = [str(directory), *training.__path__]
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        from harvest_rl.training.vector_ppo import initialize
        config = frozen_ppo_config(args.seed)
        source_config = config
        if downstream:
            path = args.acquisition_checkpoint
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            learner = FullTaskPPO.load(path)
            if learner.config != config or learner.transitions != 6144 or learner.updates != 24:
                raise ValueError('Expected matched acquisition checkpoint at 6144')
            if args.conservative or args.adaptive or args.clearance or args.stem_aware or args.learned_release:
                trained = learner
                config = dict(config)
                if args.stabilize:
                    config.update(obs_dim=121)
                elif args.clearance:
                    config.update(obs_dim=114 if args.grip_feedback else 106)
                elif args.stem_aware or args.learned_release:
                    config.update(obs_dim=92 if args.stem_aware else 94)
                if args.conservative:
                    config.update(learning_rate=.0001, epochs=2)
                if args.adaptive:
                    config.update(schedule="adaptive", desired_kl=.01)
                learner = FullTaskPPO(**config)
                if args.clearance or args.stem_aware or args.learned_release:
                    learner.inherit_acquisition(trained)
                else:
                    learner.policy.load_state_dict(trained.policy.state_dict(), strict=True)
                    learner.updates, learner.transitions = trained.updates, trained.transitions
            # Inference checkpoints omit Adam and RNG state. Avoid replaying seed 0.
            learner._rng = torch.Generator().manual_seed(args.seed+learner.transitions).get_state()
        else:
            learner = FullTaskPPO(**config)
        from harvest_rl.training.actor_warm_start import initialize as initialize_actor
        initialization = (initialize_actor(learner, mode=args.mode, actor_checkpoint=args.actor_checkpoint)
                          if not downstream else dict(mode=args.mode, continued_from=str(args.acquisition_checkpoint)))
        (out/'initialization.json').write_text(json.dumps(initialization, indent=2, allow_nan=False))
        if not continuous:
            initialize(learner, args.worlds, args.horizon, continuation=downstream)
        report = dict(scope="fit-only GPU acquisition proxy, V4, no teacher", config=config,
                      mode=args.mode, initialization=initialization,
                      schedule_seed=1000, worlds=args.worlds, horizon=args.horizon, batches=[])
        report.update(window_updates=args.window_updates, integration_only=args.integration_check,
                      max_new_controls=args.worlds*args.horizon*args.updates)
        version = "release_v8" if args.learned_release else ("extraction_v7" if args.extraction_v7 else "v5")
        if args.clearance:
            from harvest_rl.training.qflex_full_task import CLEARANCE_CONTRACT, GRIP_CONTRACT
            report.update(observation_contract=GRIP_CONTRACT if args.grip_feedback else CLEARANCE_CONTRACT,
                          contact_policy="finger_brush_v1", shaping="finger_clearance_v1")
        if args.stabilize:
            from harvest_rl.training.qflex_full_task import STABILITY_CONTRACT, stability_spec
            report.update(observation_contract=STABILITY_CONTRACT, stabilization=stability_spec())
        if args.stem_aware:
            from harvest_rl.training.qflex_full_task import STEM_CONTRACT
            report.update(observation_contract=STEM_CONTRACT,
                          extension="zero extra input weights on both networks")
        if args.learned_release:
            from harvest_rl.training.qflex_full_task import RELEASE_CONTRACT
            report.update(observation_contract=RELEASE_CONTRACT,
                          extension="zero extra input weights on both networks",
                          speed_cost="once per safe gripped break, 0.20 * clip((m/s - 0.30) / 0.70, 0, 1)")
        start = time.monotonic()
        def episode(row, policy, *, evaluate=False, detach=False):
            check_space(out)
            sid = row['scenario']
            if sid in curriculum['reserved']:
                raise ValueError('Reserved start')
            case = next(x for x in manifest['cases'] if x['split']=='train' and x['case_id']==row['case_id'])
            verify_native_case(case)
            sc = next(x for x in bank['cases'][row['case_id']] if x['scenario_id']==sid)
            review, asset, seed = resolve_inputs(case, sc)
            if str(review['evaluation_target']) != str(row['fruit']):
                raise ValueError('Target mismatch')
            review['initial_case']['joint_positions'].update(row['joints'])
            batch = measure(review, asset, seed, case['admission']['receipt_sha256'],
                            2 if evaluate and continuous else args.worlds, policy, evaluate, detach,
                            detach and args.extraction_v7, args.window_updates, args.horizon, args.interleave and not evaluate)
            batch.update(scenario=sid, tree=row['tree'], fruit=row['fruit'],
                         deterministic=evaluate, checkpoint=policy.transitions,
                         objective="controlled_detach_v1" if detach else "acquisition_v1",
                         reward_version=version if detach else "v4")
            with (out/'updates.jsonl').open('a') as f:
                print(json.dumps(batch, allow_nan=False), file=f)
            return batch

        panel = balanced(curriculum['pools']['formation'], spec['schedule_seed'], 6)
        if len({(r['tree'],r['fruit']) for r in panel}) != 6:
            raise RuntimeError('Expected six distinct fit apples')
        report.update(evaluations={}, stop='budget', check_every=12,
                      early_stop='no deterministic grasp and no training grasp in last six updates')
        if downstream:
            report.update(scope="fit-only GPU detachment and acquisition rehearsal V4",
                          detachment_reward=version,
                          source_sha256=digest, optimizer="fresh Adam", rng_seed=args.seed+6144,
                          rehearsal_fraction=.25, check_every=16,
                          early_stop="without deterministic control, stop on >50% grasp loss or "
                          "no increase in gripped breaks and no control in six recent detachment updates")
        def assess():
            path = out/f'policy_{learner.transitions:06d}.pt'
            window = len(report["batches"]) if continuous and report["batches"] else None
            learner.save(path, training_window=window)
            frozen = FullTaskPPO.load(path, restore_training=window is not None)
            obs = learner._next_observation
            if obs is None:
                obs = torch.zeros(args.worlds,config["obs_dim"])
            if not torch.equal(learner.policy.act_inference(obs), frozen.policy.act_inference(obs)):
                raise RuntimeError('Checkpoint inference changed')
            results = [episode(row, frozen, evaluate=True, detach=downstream) for row in panel]
            report['evaluations'][learner.transitions] = results
            return {key:sum(r.get(key,0) for r in results)
                    for key in ('grasps','gripped_breaks','controlled','collisions')}

        if continuous:
            report.update(check_every=8, budget_unit="simulator ticks per lane including primes",
                          evaluation_worlds=2, rehearsal_fraction=None if args.integration_check else .25)
        if continuous and downstream:
            report.update(early_stop="require 10/12 grasps and controlled detachment on two trees and fewer collisions than baseline")
        if args.interleave:
            report.update(interleaved=True, rehearsal_lanes=args.worlds//4,
                          rehearsal_fraction=.25,source_config=source_config,
                          check_every=3)
        if args.drift_panel:
            raw = args.drift_panel.read_bytes()
            audit = json.loads(raw)
            if audit["scenarios"] != [r["scenario"] for r in panel]:
                raise ValueError("Drift panel must use the same fit scenarios")
            fixed = torch.tensor(audit["observations"], dtype=torch.float32)
            if fixed.shape != (90,86) or not torch.isfinite(fixed).all():
                raise ValueError("Invalid training drift observations")
            if args.clearance or args.stem_aware or args.learned_release:
                # Archived observations lack servo state. Audit the original
                # channels only. These probes are never supplied for training.
                fixed = torch.nn.functional.pad(fixed,(0,config["obs_dim"]-86))
                report.update(drift_features="legacy 86 with zero extension")
                with torch.no_grad():
                    torch.testing.assert_close(learner.policy.act_inference(fixed),
                                               trained.policy.act_inference(fixed[:,:86]))
            @torch.no_grad()
            def hand():
                return learner.policy.act_inference(fixed)[:,7:].clamp(-1,1)
            reference = hand()
            report.update(drift_panel_sha256=hashlib.sha256(raw).hexdigest(),
                          min_hand_similarity=.5, hand_similarity=[])
        if args.integration_check:
            report.update(scope="throughput and continuity only",early_stop=None)
            baseline = None
        elif args.reuse_baseline:
            source = args.reuse_baseline.read_bytes()
            old = json.loads(source)
            previous = old["evaluations"][str(learner.transitions)]
            if (old["source_sha256"] != digest or old.get("evaluation_worlds",old["worlds"]) != (2 if continuous else args.worlds)
                    or (not continuous and old["horizon"] != args.horizon) or old["config"] != json.loads(json.dumps(source_config))
                    or [r["scenario"] for r in previous] != [r["scenario"] for r in panel]
                    or any(not r["deterministic"] or r["objective"] != "controlled_detach_v1"
                           or r["checkpoint"] != learner.transitions or r["completed"] != (2 if continuous else args.worlds)
                           for r in previous)):
                raise ValueError("Mismatched frozen training panel")
            report["baseline_sha256"] = hashlib.sha256(source).hexdigest()
            report["evaluations"][learner.transitions] = previous
            baseline = {k:sum(r[k] for r in previous) for k in ("grasps","gripped_breaks","controlled","collisions")}
        else:
            baseline = assess()
        for i, (row, detach) in enumerate(rows, 1):
            report['batches'].append(episode(row, learner, detach=detach))
            drifted = False
            if args.drift_panel:
                similarity = float(torch.nn.functional.cosine_similarity(reference,hand(),dim=1).mean())
                report["hand_similarity"].append(similarity)
                drifted = similarity < report["min_hand_similarity"]
            if continuous and not drifted and not args.integration_check and i % report["check_every"] and i < len(rows):
                learner.save(out/f"window_{i:03d}.pt", training_window=i)
            if args.integration_check:
                learner.save(out/"integration_only.pt")
                restored = FullTaskPPO.load(out/"integration_only.pt")
                with torch.no_grad():
                    x = learner._next_observation
                    if not torch.equal(learner.policy.act_inference(x), restored.policy.act_inference(x)):
                        raise RuntimeError("Checkpoint mismatch")
                break
            if drifted or i % report['check_every'] == 0 or i == len(rows):
                current = assess()
                reason = None
                if continuous and downstream:
                    passed = continuous_gate(report["evaluations"][learner.transitions])
                    passed = passed and current["collisions"] < baseline["collisions"]
                    report["passes_development_gate"] = passed
                    if not passed:
                        reason = 'insufficient_deterministic_transfer'
                elif downstream:
                    reason = stop_reason(baseline, current, report['batches'])
                elif not current['grasps'] and not any(r['grasps'] for r in report['batches'][-6:]):
                    reason = 'no_recent_grasps'
                if drifted:
                    report["passes_development_gate"] = False
                    report["stop"] = "hand_drift"
                    break
                if reason and i < len(rows):
                    report['stop'] = reason
                    break
        report['wall_seconds_including_evaluation'] = time.monotonic()-start
        check_space(out)
        (out/'RESULT.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        app.close()


def measure(review, asset, seed, ref, N, learner, evaluate, detach, shaped, window_updates, horizon, interleave, *, collector=None):
    import torch
    from harvest_rl.training.vector_ppo import train_update, collect
    from isaacsim.core.utils.stage import get_current_stage,create_new_stage
    from isaaclab.assets import RigidObject,RigidObjectCfg
    from harvest_rl.pluck.env_cfg import PluckEnvCfg
    from harvest_rl.orchard_dense_env_cfg import configure_dense_inventory
    from harvest_rl.orchard_mounted_basket import MountedBasketSpec,spawn_mounted_basket
    from harvest_rl.orchard_mounted_env import configure_dense_mounted_case
    from harvest_rl.dense_stance import bind_reviewed_stance
    from harvest_rl.compat import backend_quat_xyzw
    from harvest_rl.camera_joint_filters import apply_camera_joint_filters
    
    from harvest_rl.training.dense_video_recovery import validate_initial_case
    from harvest_rl.training.tensor_bridge import make_probe_env
    from harvest_rl.mounted_native_telemetry import inspect_collision_geometry
    from pxr import PhysxSchema
    from pxr import UsdPhysics
    def unscored(*a):raise RuntimeError('No task scoring in GPU probe')
    def spawn(env):
        stage=get_current_stage()
        for i in range(N):
            spec=env.cfg.mounted_spec
            mount=dataclasses.replace(spec,**{k:v.replace('/env_0/',f'/env_{i}/') for k,v in vars(spec).items() if isinstance(v,str)})
            proof=apply_camera_joint_filters(stage,mount.robot_prim_path)
            assert len(proof['pairs'])==18
            spawn_mounted_basket(stage,mount)
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and ('/Robot/' in str(p.GetPath()) or str(p.GetPath()).endswith('/MountedBasket')):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)
        env._mounted_body=RigidObject(RigidObjectCfg(prim_path='/World/envs/env_.*/MountedBasket',spawn=None))
        env.scene.rigid_objects['mounted_basket']=env._mounted_body
    create_new_stage()
    torch.manual_seed(seed)
    target=validate_initial_case(review,asset,review['initial_case'])
    cfg=PluckEnvCfg()
    cfg.scene.num_envs=1
    cfg.cameras=False
    cfg.seed=seed
    cfg.scene.apple.spawn.usd_path=asset['apple_usd']
    cfg.case_branches=json.loads(Path(asset['source_tree_json']).read_text())['branches']
    bind_reviewed_stance(cfg,review['robot_stance'],backend_quat_xyzw)
    cfg.dense_initial_joint_positions=dict(review['initial_case']['joint_positions'])
    cfg=configure_dense_inventory(cfg,asset['inventory'],asset['tree_usd'],active_fruit_id=target)
    cfg=configure_dense_mounted_case(cfg,MountedBasketSpec(**review['mount']),
        diagnostic_target_ids=review['target_order'],contact_reader=unscored,safety_reader=unscored,
        prior_failures=review['history']['native_reset_historical_failures'],runtime_review_reference=ref,
        contact_review={**review['contact_review'],'runtime_review_reference':ref},
        history_review_reference=ref,max_task_seconds=30.,camera_joint_filters=True)
    cfg.scene.num_envs=N
    cfg.scene.replicate_physics=False
    cfg.sim.device='cuda:0'
    cfg.dense_setup_callback=spawn
    for name,sensor in vars(cfg.scene).items():
        if name=='apple_contact' or name.startswith('dense_contact_'):
            sensor.filter_prim_paths_expr[0]='{ENV_REGEX_NS}/MountedBasket'
    cfg.dense_integration_scope='tensor_probe_only'
    env=make_probe_env()(cfg=cfg)
    try:
        assert env._robot.data.joint_pos.is_cuda and len(env._dense_records)==len(cfg.dense_inventory)
        geometry=inspect_collision_geometry(get_current_stage(),batch_vertices=True)
        bounds=geometry['actor_bounds']
        env.reset(seed=seed)
        env.prepare(bounds)
        if learner.config["obs_dim"] in (106, 114, 121):
            env.enable_clearance(geometry)
        if evaluate:
            return collect(env, learner, evaluate=True, detach=detach, shaped=shaped)
        if collector is not None:
            return collector(env)
        if window_updates > 1:
            from harvest_rl.training.vector_ppo import ContinuousRollout
            stream = ContinuousRollout(env, learner, horizon, detach=detach, interleave=interleave)
            history = []
            for _ in range(window_updates):
                update = train_update(env, learner, detach=detach, stream=stream)
                if update['actor_delta_l2'] <= 0 or update['controls'] + update['primes'] != N*horizon:
                    raise RuntimeError("Invalid live batch")
                history.append(update)
            totals = {k:sum(r[k] for r in history) for k in (
                "stability_credit","brushes","release_cost","rehearsal_controls","rehearsal_grasps","rehearsal_failures","rehearsal_collisions","rehearsal_deadlines",
                "grasps","failures","deadlines","collisions","primes","idle","reward","completed",
                "controls","seconds","update_seconds","attached_hold5","breaks","breaks_after_grasp",
                "gripped_breaks","controlled") if k in history[0]}
            # Only a true scene switch or the overall budget cuts a live episode.
            return dict(totals, censored=history[-1]["continuing"], history=history,
                        longest=max(r['longest'] for r in history), transitions=learner.transitions)
        result = train_update(env, learner, detach=detach, shaped=shaped)
        if not result['actor_delta_l2']:
            raise RuntimeError('No actor update')
        return result
    finally:
        env.close()


def check_space(path):
    if shutil.disk_usage(path).free < 6*1024**3:
        raise RuntimeError('Insufficient free space')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--worlds', type=int, choices=[2,8,32,64], default=2)
    parser.add_argument('--horizon', type=int, choices=range(1,181), default=128, metavar='1..180')
    parser.add_argument('--updates', type=int, default=24)
    parser.add_argument('--window-updates', type=int, default=1,
                        help='PPO updates in one physical scene before a curriculum switch')
    parser.add_argument('--integration-check', action='store_true',
                        help='One continuous training window without scoring')
    parser.add_argument('--drift-panel',type=Path)
    parser.add_argument('--interleave',action='store_true',help='Use one of every four worlds for V4 rehearsal')
    parser.add_argument('--conservative',action='store_true',help='Fine-tune at 0.0001 for two epochs')
    parser.add_argument('--adaptive',action='store_true',help='Use native RSL-RL adaptive LR, desired KL 0.01')
    parser.add_argument('--acquisition-checkpoint', type=Path)
    parser.add_argument('--stabilize', action='store_true',
                        help='Grip feedback plus arm tracking errors and five-step post-break stability')
    parser.add_argument('--grip-feedback', action='store_true',
                        help='Clearance plus log-scaled finger forces and attached stem tension')
    parser.add_argument('--clearance', action='store_true',
                        help='V5 with finger clearance, progress shaping and incidental wood brushes')
    parser.add_argument('--stem-aware', action='store_true',
                        help='V5 with stem tip offset and apple velocity relative to the palm')
    parser.add_argument('--learned-release',action='store_true',
                        help='94-input policy with a one-time extraction speed cost')
    parser.add_argument('--extraction-v7', action='store_true')
    parser.add_argument('--reuse-baseline', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', choices=['cold', 'actor_warm_start'], default='cold')
    parser.add_argument('--actor-checkpoint', type=Path, help='IK-fitted PPO actor with .fit.json provenance')
    args = parser.parse_args()
    if (args.mode == 'actor_warm_start') != (args.actor_checkpoint is not None):
        parser.error('--actor-checkpoint is required by, and only valid with, --mode actor_warm_start')
    if args.actor_checkpoint and args.acquisition_checkpoint:
        parser.error('Actor warm start initializes fresh learners, not RL continuations')
    if args.stabilize:
        args.grip_feedback = True
    if args.grip_feedback:
        args.clearance = True
    if args.clearance and args.reuse_baseline:
        parser.error("Re-evaluate baseline with the shared brush policy")
    if sum((args.stem_aware, args.learned_release, args.clearance)) > 1:
        parser.error("Choose one observation extension")
    if (args.interleave or args.conservative or args.adaptive or args.clearance or args.stem_aware or args.learned_release) and (
            not args.acquisition_checkpoint or args.window_updates < 2 or args.extraction_v7):
        parser.error("Fine-tuning options require continuous V5 detachment")
    if args.drift_panel and (not args.interleave or args.integration_check):
        parser.error("Drift monitoring requires scored interleaved training")
    if args.interleave and args.worlds % 4:
        parser.error("Require four-lane rehearsal groups")
    if (args.extraction_v7 or args.reuse_baseline) and not args.acquisition_checkpoint:
        parser.error("Detachment options require an acquisition checkpoint")
    if args.updates < 1 or args.window_updates < 1 or args.updates % args.window_updates:
        parser.error('Require complete scene windows')
    if args.integration_check and (args.updates != args.window_updates or args.window_updates < 2):
        parser.error('Integration checks require one multi-update window')
    if args.window_updates > 1 and (args.extraction_v7 or args.horizon < 2 or
                                    args.worlds*(args.horizon//2)<8):
        parser.error('Continuous windows require V4/V5 and enough live samples')
    if args.window_updates == 1 and args.worlds*args.horizon != frozen_ppo_config(args.seed)["rollout_steps"]:
        parser.error('Require the shared 256-transition PPO update')
    manifest = load_manifest(args.manifest.resolve())
    lock = Path(manifest['runtime_lock_path']).resolve()
    out = args.output.resolve()
    if ROOT.parent not in lock.parents or ROOT.parent not in out.parents:
        raise ValueError('Expected isolated runtime workspace')
    with lock.open('r') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if competing_trials():
            raise RuntimeError('Competing trial')
        check_space(out.parent)
        out.mkdir()
        run(args, manifest, out)


if __name__ == '__main__':
    main()
