"""Vectorized Qflex acquisition and controlled detachment. Use with the locked isolated dense-runtime launcher.

Training only, on the fit pool of the shared end-to-end curriculum. ``--mode
cold`` (default) or ``--mode actor_warm_start --actor-checkpoint`` with an
IK-fitted actor (fit_ik_actor.py): only the actor differs, applied before the
first transition and verified by actor_warm_start.initialize. No demonstration
replay or teacher actions during RL. ``--resume`` accepts only this trainer's
own checkpoints (exact at scene-window boundaries) and never re-initializes.
"""
import argparse
import contextlib
import dataclasses
import fcntl
import json
import math
import os
import time
from pathlib import Path

from train_qflex_full_task import ROOT, verify_native_case, frozen_config
from train_vector_ppo import schedule, check_space
from qflex_comparison import load_manifest
from qflex_reset_variation import load_bank, resolve_inputs
from prepare_cases import verify_curriculum_relocation
from grasp_curriculum import end_to_end_binding, balanced
from harvest_rl.dense_runtime_review import competing_trials

CONTRACTS = {86: "qflex_full_pick_place_86_v1", 92: "harvest_stem_92_v1",
             106: "harvest_clearance_106_v1", 114: "harvest_grip_114_v1", 121: "harvest_stability_121_v1"}


def learner_config(args):
    config = frozen_config(args.seed, CONTRACTS[args.observation])
    for key in ("hidden_sizes", "flow_steps", "gradient_steps", "capacity", "gamma"):
        value = getattr(args, key)
        if value is not None:
            config[key] = tuple(value) if key == "hidden_sizes" else value
    return config


def trainer_config(args):
    return dict(learning_starts=args.learning_starts, update_to_data=args.update_to_data,
                batch_size=args.batch_size, random_steps=args.random_steps,
                transition_budget=args.transition_budget)


def window_rows(args, pool, schedule_seed, start):
    """Deterministic scene schedule; resumption skips completed windows."""
    # Every window of at least two ticks collects at least one control per lane.
    count = math.ceil(args.transition_budget / args.worlds) + start
    detach = args.objective == "controlled_detach_v1"
    if detach and args.rehearsal == "windows":
        rows = schedule(pool, schedule_seed, count, True)
    else:
        rows = [(row, detach) for row in balanced(pool, schedule_seed, count)]
    return rows[start:]


def run(args, manifest, out):
    os.environ.setdefault("JAX_PLATFORMS", args.jax_platform)
    import numpy as np
    import torch
    import harvest_rl
    from isaaclab.app import AppLauncher
    torch.set_num_threads(1)
    bank = load_bank(manifest)
    verify_curriculum_relocation(manifest, bank)
    spec = dict(schedule_seed=args.schedule_seed, episode_budget=10)
    end_to_end_binding(spec, manifest, bank, args.curriculum_dir)
    curriculum = spec['curriculum']
    pool = curriculum['pools'][args.pool]
    # Compile JAX before Kit startup; this neither collects nor updates.
    directory = Path(__file__).resolve().parent
    if directory != ROOT/'scripts':
        harvest_rl.__path__.insert(0, str(directory))
        import harvest_rl.training as training
        training.__path__ = [str(directory), *training.__path__]
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex
    from harvest_rl.training.vector_qflex import Trainer, batched
    from harvest_rl.training.actor_warm_start import initialize
    if args.resume:
        initialization = dict(mode=args.mode, resumed_from=str(args.resume))
        trainer = Trainer.load(args.resume)
        if args.random_steps is None:
            args.random_steps = trainer.config['random_steps']
        fixed = lambda c: {k: v for k, v in c.items() if k != "transition_budget"}
        if fixed(trainer.config) != fixed(trainer_config(args)) or trainer.learner.config != learner_config(args):
            raise ValueError("Resume requires the same learner and replay schedule")
        # A later curriculum stage may extend the total budget, never shrink it.
        if args.transition_budget < trainer.transitions:
            raise ValueError("Budget already spent")
        trainer.config["transition_budget"] = args.transition_budget
    else:
        learner = AcquisitionQflex(**learner_config(args))
        # Before the first RL transition; Trainer then starts from this learner.
        initialization = initialize(learner, mode=args.mode, actor_checkpoint=args.actor_checkpoint,
                                    contract=CONTRACTS[args.observation])
        trainer = Trainer(learner, **trainer_config(args))
    learner = trainer.learner
    dim = learner.config["obs_dim"]
    trainer.policy(np.zeros((args.worlds, dim), np.float32), deterministic=True)
    batched(learner)
    detach = args.objective == "controlled_detach_v1"
    shaped = detach and args.detachment_reward == "extraction_v7"
    scenes = None
    visits = {}
    if getattr(args,"detached_bank",None):
        from harvest_rl.training.detached_curriculum import identity, load_bank as detached_bank, panel as fit_panel, schedule as fit_schedule
        pool = fit_panel(pool,curriculum["reserved"])
        scenes = detached_bank(args.detached_bank,args.bank_sha256,pool)
        rows = [(r,True) for block in fit_schedule(pool,math.ceil(args.transition_budget/96)) for r in block]
    else:
        rows = window_rows(args, pool, spec['schedule_seed'], trainer.windows)
    app = AppLauncher(headless=True, device='cuda:0', enable_cameras=False,
        kit_args=f"--portable-root {out}/kit --/log/file={out}/kit.log").app
    try:
        (out/'initialization.json').write_text(json.dumps(initialization, indent=2, allow_nan=False))
        report = dict(scope=f"fit-only GPU Qflex, {args.mode}, no teacher during RL", algorithm="qflex",
                      bank_sha256=getattr(args,"bank_sha256",None), mode=args.mode, initialization=initialization,
                      config=learner.config, training=trainer.config,
                      observation_contract=learner.observation_contract,
                      schedule_seed=spec['schedule_seed'], pool=args.pool, worlds=args.worlds,
                      horizon=args.horizon, window_blocks=args.window_blocks,
                      objective=args.objective, rehearsal=args.rehearsal,
                      reward_version=args.detachment_reward if detach else "v4",
                      budget_unit="collected controls excluding primes, idle and clipped lanes",
                      resumed_from=str(args.resume) if args.resume else None,
                      resumed_transitions=trainer.transitions, batches=[], evaluations={},
                      check_every=args.check_every, evaluation_worlds=args.eval_worlds,
                      integration_only=args.integration_check, stop='budget')
        if args.observation in (106, 114, 121):
            report.update(contact_policy="finger_brush_v1", shaping="finger_clearance_v1")
        if args.observation == 121:
            from harvest_rl.training.qflex_full_task import stability_spec
            report.update(stabilization=stability_spec())
        if args.observation == 92:
            report.update(extension="stem tip offset and apple slip velocity relative to the palm")
        start = time.monotonic()

        def episode(row, *, evaluate=False, objective_detach=detach, policy=None):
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
            if row.get('joints'):
                review['initial_case']['joint_positions'].update(row['joints'])
            worlds = args.eval_worlds if evaluate else args.worlds
            interleave = args.rehearsal == "lanes" and objective_detach and not evaluate
            starts = None
            if scenes and not evaluate:
                key = identity(row)
                starts = scenes[key], visits.get(key,0)
                visits[key] = starts[1]+1
            batch = measure(review, asset, seed, case['admission']['receipt_sha256'], worlds,
                            trainer, policy, evaluate, objective_detach, shaped and objective_detach,
                            args.window_blocks, args.horizon, interleave, (str(row['tree']), str(row['fruit'])), starts=starts)
            batch.update(scenario=sid, tree=row['tree'], fruit=row['fruit'], deterministic=evaluate,
                         checkpoint=trainer.transitions,
                         objective="controlled_detach_v1" if objective_detach else "acquisition_v1",
                         reward_version=(args.detachment_reward if objective_detach else "v4"))
            with (out/'updates.jsonl').open('a') as f:
                print(json.dumps(batch, allow_nan=False), file=f)
            return batch

        panel = balanced(pool, spec['schedule_seed'], args.panel_size)

        def assess():
            path = out/f'policy_{trainer.transitions:08d}.pkl'
            trainer.save(path)
            frozen = AcquisitionQflex.load(path)
            probe = np.stack([x for x, *_ in learner.replay[-args.worlds:]]) if learner.replay else \
                np.zeros((args.worlds, dim), np.float32)
            if not np.array_equal(batched(frozen)(probe, deterministic=True),
                                  trainer.policy(probe, deterministic=True)):
                raise RuntimeError('Checkpoint inference changed')
            results = [episode(row, evaluate=True, policy=frozen) for row in panel]
            report['evaluations'][trainer.transitions] = results
            return {key: sum(r.get(key, 0) for r in results)
                    for key in ('grasps', 'gripped_breaks', 'controlled', 'collisions')}

        if not args.integration_check and not args.skip_initial_evaluation:
            assess()
        for i, (row, window_detach) in enumerate(rows, trainer.windows + 1):
            if trainer.remaining <= 0:
                break
            if (out/'STOP_REQUESTED').exists():
                report['stop'] = 'user_stopped'
                break
            report['batches'].append(episode(row, objective_detach=window_detach))
            if args.integration_check:
                path = out/'integration_only.pkl'
                trainer.save(path)
                restored = Trainer.load(path)
                probe = np.stack([x for x, *_ in learner.replay[-args.worlds:]])
                if not np.array_equal(restored.policy(probe, deterministic=True),
                                      trainer.policy(probe, deterministic=True)):
                    raise RuntimeError('Checkpoint mismatch')
                report['stop'] = 'integration_check'
                break
            if trainer.remaining <= 0 or i % args.check_every == 0:
                assess()
            elif args.save_every and i % args.save_every == 0:
                trainer.save(out/f'window_{i:05d}.pkl')
        report.update(transitions=trainer.transitions, updates=learner.updates,
                      windows=trainer.windows, replay_rows=len(learner.replay),
                      warmup=trainer.warmup.summary() if trainer.warmup else None,
                      wall_seconds_including_evaluation=time.monotonic()-start)
        check_space(out)
        (out/'RESULT.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        app.close()


@contextlib.contextmanager
def probe_scene(review, asset, seed, ref, N):
    """The same dense tensor-probe scene as train_vector_ppo.measure."""
    import torch
    from isaacsim.core.utils.stage import get_current_stage, create_new_stage
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from harvest_rl.pluck.env_cfg import PluckEnvCfg
    from harvest_rl.orchard_dense_env_cfg import configure_dense_inventory
    from harvest_rl.orchard_mounted_basket import MountedBasketSpec, spawn_mounted_basket
    from harvest_rl.orchard_mounted_env import configure_dense_mounted_case
    from harvest_rl.dense_stance import bind_reviewed_stance
    from harvest_rl.compat import backend_quat_xyzw
    from harvest_rl.camera_joint_filters import apply_camera_joint_filters
    from harvest_rl.training.dense_video_recovery import validate_initial_case
    from harvest_rl.training.tensor_bridge import make_probe_env
    from harvest_rl.mounted_native_telemetry import inspect_collision_geometry
    from pxr import PhysxSchema, UsdPhysics

    def unscored(*a): raise RuntimeError('No task scoring in GPU probe')

    def spawn(env):
        stage = get_current_stage()
        for i in range(N):
            spec = env.cfg.mounted_spec
            mount = dataclasses.replace(spec, **{k: v.replace('/env_0/', f'/env_{i}/')
                                                 for k, v in vars(spec).items() if isinstance(v, str)})
            proof = apply_camera_joint_filters(stage, mount.robot_prim_path)
            assert len(proof['pairs']) == 18
            spawn_mounted_basket(stage, mount)
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and ('/Robot/' in str(p.GetPath()) or str(p.GetPath()).endswith('/MountedBasket')):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)
        env._mounted_body = RigidObject(RigidObjectCfg(prim_path='/World/envs/env_.*/MountedBasket', spawn=None))
        env.scene.rigid_objects['mounted_basket'] = env._mounted_body

    create_new_stage()
    torch.manual_seed(seed)
    target = validate_initial_case(review, asset, review['initial_case'])
    cfg = PluckEnvCfg()
    cfg.scene.num_envs = 1
    cfg.cameras = False
    cfg.seed = seed
    cfg.scene.apple.spawn.usd_path = asset['apple_usd']
    cfg.case_branches = json.loads(Path(asset['source_tree_json']).read_text())['branches']
    bind_reviewed_stance(cfg, review['robot_stance'], backend_quat_xyzw)
    cfg.dense_initial_joint_positions = dict(review['initial_case']['joint_positions'])
    cfg = configure_dense_inventory(cfg, asset['inventory'], asset['tree_usd'], active_fruit_id=target)
    cfg = configure_dense_mounted_case(cfg, MountedBasketSpec(**review['mount']),
        diagnostic_target_ids=review['target_order'], contact_reader=unscored, safety_reader=unscored,
        prior_failures=review['history']['native_reset_historical_failures'], runtime_review_reference=ref,
        contact_review={**review['contact_review'], 'runtime_review_reference': ref},
        history_review_reference=ref, max_task_seconds=30., camera_joint_filters=True)
    cfg.scene.num_envs = N
    cfg.scene.replicate_physics = False
    cfg.sim.device = 'cuda:0'
    cfg.dense_setup_callback = spawn
    for name, sensor in vars(cfg.scene).items():
        if name == 'apple_contact' or name.startswith('dense_contact_'):
            sensor.filter_prim_paths_expr[0] = '{ENV_REGEX_NS}/MountedBasket'
    cfg.dense_integration_scope = 'tensor_probe_only'
    env = make_probe_env()(cfg=cfg)
    try:
        assert env._robot.data.joint_pos.is_cuda and len(env._dense_records) == len(cfg.dense_inventory)
        bounds = inspect_collision_geometry(get_current_stage(), batch_vertices=True)['actor_bounds']
        env.reset(seed=seed)
        env.prepare(bounds)
        yield env
    finally:
        env.close()


def measure(review, asset, seed, ref, N, trainer, policy, evaluate, detach, shaped, blocks, horizon,
            interleave, label, *, starts=None):
    from harvest_rl.training.vector_qflex import collect, train_window
    with probe_scene(review, asset, seed, ref, N) as env:
        if evaluate:
            return collect(env, policy, evaluate=True, detach=detach, shaped=shaped)
        if starts is not None:
            from harvest_rl.training.detached_curriculum import DetachedStarts
            from isaacsim.core.utils.stage import get_current_stage
            from harvest_rl.mounted_native_telemetry import inspect_collision_geometry
            env.enable_clearance(inspect_collision_geometry(get_current_stage(),batch_vertices=True))
            starts = DetachedStarts(env,*starts)
        result = train_window(env, trainer, blocks=blocks, ticks=horizon, detach=detach,
                              shaped=shaped, interleave=interleave, label=label, starts=starts)
        if result['controls'] + result['primes'] + result['idle'] != N*sum(r['ticks'] for r in result['history']):
            raise RuntimeError("Invalid live window")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--worlds', type=int, default=2)
    parser.add_argument('--horizon', type=int, default=128, help='Simulator ticks per lane per logged block')
    parser.add_argument('--window-blocks', type=int, default=1,
                        help='Blocks in one physical scene before a curriculum switch')
    parser.add_argument('--transition-budget', type=int, required=True,
                        help='Collected controls; primes, idle and budget-clipped lanes excluded')
    parser.add_argument('--learning-starts', type=int, default=256)
    parser.add_argument('--update-to-data', type=float, default=1.,
                        help='Optimizer updates per collected control after learning starts')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--random-steps', type=int,
                        help='Cold default: random through first update. Warm default: zero. Explicit zero reproduces legacy cold collection.')
    parser.add_argument('--observation', type=int, choices=sorted(CONTRACTS), default=86)
    parser.add_argument('--hidden-sizes', type=int, nargs='+')
    parser.add_argument('--flow-steps', type=int)
    parser.add_argument('--gradient-steps', type=int)
    parser.add_argument('--capacity', type=int)
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--objective', choices=['acquisition_v1', 'controlled_detach_v1'], default='acquisition_v1')
    parser.add_argument('--detachment-reward', choices=['v5', 'extraction_v7'], default='v5')
    parser.add_argument('--rehearsal', choices=['none', 'windows', 'lanes'], default='none',
                        help='Detachment only: V4 acquisition on one window or one lane in four')
    parser.add_argument('--pool', choices=['formation', 'approach', 'reach', 'nominal'], default='formation')
    parser.add_argument('--curriculum-dir', type=Path, default=ROOT/'configs/harvest_training/end_to_end_v1')
    parser.add_argument('--schedule-seed', type=int, default=1000)
    parser.add_argument('--check-every', type=int, default=8, help='Windows between deterministic panels')
    parser.add_argument('--save-every', type=int, default=0, help='Windows between resumable checkpoints')
    parser.add_argument('--eval-worlds', type=int, default=2)
    parser.add_argument('--panel-size', type=int, default=6)
    parser.add_argument('--skip-initial-evaluation', action='store_true')
    parser.add_argument('--integration-check', action='store_true',
                        help='One training window and a checkpoint round trip, without scoring')
    parser.add_argument('--resume', type=Path, help="This trainer's own window or policy checkpoint")
    parser.add_argument('--mode', choices=['cold', 'actor_warm_start'], default='cold')
    parser.add_argument('--actor-checkpoint', type=Path, help='IK-fitted Qflex actor with .fit.json provenance')
    parser.add_argument('--jax-platform', default='cpu', help='JAX_PLATFORMS unless already set')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--detached-bank',type=Path)
    parser.add_argument('--bank-sha256')
    args = parser.parse_args()
    if args.random_steps is None and not args.resume:
        args.random_steps = args.learning_starts if args.mode == 'cold' else 0
    if bool(args.detached_bank)!=bool(args.bank_sha256):
        parser.error("Supply both detached bank and digest")
    if args.detached_bank and (args.resume or args.worlds!=32 or args.schedule_seed!=1000
            or args.observation!=121 or args.pool!="formation" or args.rehearsal!="lanes"
            or args.horizon*args.window_blocks<4):
        parser.error("Detached starts require fresh 32-lane formation windows, seed 1000, 121 inputs and lane rehearsal")
    if args.worlds < 1 or args.eval_worlds < 1 or args.horizon < 1 or args.window_blocks < 1:
        parser.error('Require positive world, horizon and block counts')
    if args.horizon * args.window_blocks < 2:
        parser.error('A window needs a prime tick and at least one control')
    if args.rehearsal != 'none' and args.objective != 'controlled_detach_v1':
        parser.error('Rehearsal applies to detachment')
    if args.rehearsal == 'lanes' and args.worlds % 4:
        parser.error('Require four-lane rehearsal groups')
    if args.detachment_reward == 'extraction_v7' and args.objective != 'controlled_detach_v1':
        parser.error('Extraction shaping requires detachment')
    if args.observation == 121 and (args.detachment_reward != 'v5' or args.gamma not in (None, .999)):
        parser.error("Stabilization requires V5 and gamma .999")
    if (args.mode == 'actor_warm_start') != (args.actor_checkpoint is not None):
        parser.error('--actor-checkpoint is required by, and only valid with, --mode actor_warm_start')
    if args.resume and args.actor_checkpoint:
        parser.error('Resuming never re-initializes the actor')
    if args.check_every < 1 or args.save_every < 0:
        parser.error('Invalid checkpoint cadence')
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
