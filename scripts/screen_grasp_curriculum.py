"""Screen training-only resets. No learner, scripted steps or validation poses."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys

from train_qflex_full_task import ROOT, file_sha256, verify_native_case
from qflex_comparison import canonical_sha256, load_manifest
from qflex_reset_variation import load_bank, resolve_inputs

# Fixed relative geometry from training fruit 28, control 120 before first touch.
# Only the pre-contact pose is shared, never actions, rewards or trajectories.
REFERENCE = "7fe38d37bc4a923c58fddc30df738fcb9c3e047c8cc7e64d6f12e120166d1e2e"
PALM = [-.08754332, -.10936312, -.06253076]
QUAT = [-.24591708, -.31185606, .51002157, .76298672]
HAND = [.090200, .962719, .118061, -.078302, -.087231, -.165257, -.279408]
FINGERS = ['left_hand_'+k+'_joint' for k in
           ('thumb_0','thumb_1','thumb_2','middle_0','middle_1','index_0','index_1')]


def pose(review, asset, stage):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from harvest_rl.reach_ik import OpenReachIK

    initial = review['initial_case']
    home = initial['joint_positions']
    stance = review['robot_stance']
    fruit = next(r['fruit']['center'] for r in asset['inventory']
                 if r['target_id'] == initial['target_id'])
    ik = OpenReachIK(list(home),list(home.values()),stance['position_m'],stance['orientation_xyzw'])
    world = Rotation.from_euler('z',-stance['policy_frame_yaw_deg'],degrees=True)
    retreat = .004
    goal = fruit + world.apply(np.array(PALM)-[0,retreat,0])
    rotation = (world*Rotation.from_quat(QUAT)).as_matrix()
    limits = {j['name']:j['limits'] for j in ik.chain['joints']}
    lo,hi = np.array([limits[k] for k in ik.names]).T
    seed = np.array([-.63,-.08,-.52,.20,-.91,-.21,.39])

    def residual(q):
        palm = ik.forward(q)
        return np.r_[palm[:3,3]-goal,
                     .2*Rotation.from_matrix(rotation@palm[:3,:3].T).as_rotvec(),
                     .001*(q-seed)]

    fit = least_squares(residual,seed,bounds=(lo+.01,hi-.01),max_nfev=180)
    if np.linalg.norm(fit.fun[:6]) > .003:
        raise ValueError('Unreachable palm pose')
    arm = dict(zip(ik.names,fit.x.tolist()))
    hand = dict(zip(FINGERS,HAND))
    if stage != 'formation':
        # Back the arm toward home until the predicted fingertip centroid is
        # at the stage distance. The straight palm translation cut through the fruit.
        # Link origins at the same pre-contact sample, in the canonical policy frame.
        offsets = np.array([[.039593,.069540,.019567],[.069497,-.004615,.011255],
                            [.030405,-.003226,.052905]])
        local_centroid = Rotation.from_quat(QUAT).inv().apply(-offsets.mean(axis=0)-PALM)
        target = {'approach':.11,'reach':.20}[stage]
        nominal = np.array([home[k] for k in ik.names])
        for frac in np.linspace(.01,1.,100):
            q = fit.x + frac*(nominal-fit.x)
            transform = ik.forward(q)
            predicted = transform[:3,3]+transform[:3,:3]@local_centroid
            if np.linalg.norm(predicted-fruit)>=target:
                arm = dict(zip(ik.names,q.tolist()))
                break
        else:
            raise ValueError('No home-directed backoff at the required distance')
    # Keep the scenario-specific finger perturbations around the new hand pose.
    hand = {k:v+home[k]-initial['policy_home_joint_positions'][k] for k,v in hand.items()}
    return {**arm,**hand}


def geometry(env):
    import torch
    from harvest_rl.compat import as_torch, canonical_quat
    from harvest_rl.finger_contact_ik import closest_triangle_point, rotate
    state = env.get_state()
    apple = state['apple_pos'][0]
    links = json.loads((ROOT/'harvest_rl/harvest_rl/assets/dex3_distal_hulls.json').read_text())['links']
    pos = as_torch(env._robot.data.body_pos_w)[0]-env.scene.env_origins[0]
    quat = canonical_quat(as_torch(env._robot.data.body_quat_w))[0]
    vectors, gaps = {}, {}
    for name,entry in links.items():
        role = name.split('_')[2]
        i = env._robot.body_names.index(name)
        inverse = torch.cat((-quat[i,:3],quat[i,3:]))
        local = rotate(inverse,apple-pos[i])
        triangles = pos.new_tensor(entry['vertices'])[torch.tensor(entry['triangles'],device=env.device)]
        vector = rotate(quat[i],closest_triangle_point(local,triangles)-local)
        vectors[role] = vector/torch.linalg.norm(vector)
        gaps[role] = 1000*(float(torch.linalg.norm(vector))-env.cfg.fruit.radius)
    cosines = {k:float(vectors['thumb']@vectors[k]) for k in ('index','middle')}
    return dict(gap_mm=gaps,cosines=cosines,attached=bool(state['apple_attached'][0]),
                grasp=bool(state['grasp_contact'][0]),
                closest_proxy_cm=100*float(torch.linalg.norm(env._grasp_point()[0]-apple)))


def eligible(stage, metrics):
    if metrics['grasp'] or not metrics['attached'] or metrics['touch']:
        return False
    gaps = metrics['gap_mm']
    if not all(math.isfinite(v) and v>0 for v in gaps.values()):
        return False
    if stage == 'formation':
        return gaps['thumb']<=18 and any(gaps[k]<=18 and c<0 for k,c in metrics['cosines'].items())
    lo,hi = {'approach':(7,16),'reach':(13,27)}[stage]
    return lo<=metrics['closest_proxy_cm']<=hi


def screen(args,manifest):
    import torch
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    out = args.output
    bank = load_bank(manifest)
    torch.set_num_threads(1)
    app = AppLauncher(headless=True,device="cpu",enable_cameras=False,
                      kit_args=f"--portable-root {out}/kit --/log/file={out}/kit.log").app
    rows = []
    try:
        for case in manifest['cases']:
            if case['split']!='train':
                continue
            verify_native_case(case)
            for s in bank['cases'][case['case_id']]:
                for stage in args.stages:
                    review,asset,seed = resolve_inputs(case,s)
                    i = len(rows)
                    row = dict(case_id=case['case_id'],tree=case['tree_id'],fruit=case['target_id'],
                               scenario=s['scenario_id'],parent=canonical_sha256(s),stage=stage,
                               index=i,passed=False)
                    try:
                        row['joints'] = pose(review,asset,stage)
                        initial = review['initial_case']
                        initial['joint_positions'].update(row['joints'])
                        handle = open_dense_episode(review,asset,out,i,case['admission']['receipt_sha256'],
                                                    initial_case=initial,reset_seed=seed,max_task_seconds=30.)
                        try:
                            row.update(geometry(handle.env))
                        finally:
                            handle.close()
                        windows = [json.loads(l) for l in (out/f'episode{i:04d}/raw_contacts.jsonl').read_text().splitlines()]
                        if not windows:
                            raise RuntimeError('Missing prime evidence')
                        row['touch'] = any(any('/Robot/' in a for a in (c['actor0'],c['actor1']))
                                           and any(a.endswith('/Apple_'+case['target_id']) for a in (c['actor0'],c['actor1']))
                                           for w in windows for c in w['contacts'])
                        row['passed'] = eligible(stage,row)
                    except ValueError as error:
                        row['rejection'] = str(error)
                    rows.append(row)
                    print(i,row['scenario'],stage,row['passed'],row.get('gap_mm'),row.get('rejection'),flush=True)
        result = dict(schema='grasp_reset_screen_v1',reference_trace=REFERENCE,
                      source=file_sha256(__file__),manifest=canonical_sha256(manifest),rows=rows)
        with (out/'bank.json').open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)
    finally:
        app.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stages',nargs='+',choices=['formation','approach','reach'],default=['formation'])
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    from harvest_rl.dense_runtime_review import competing_trials
    with Path(manifest['runtime_lock_path']).open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials():
            sys.exit('Competing simulator')
        args.output.mkdir()
        screen(args,manifest)
