"""Shared training-only reset schedule. No policy inputs or evaluation overrides."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

if __package__:
    from .qflex_reset_variation import digest
else:
    from qflex_reset_variation import digest

CONTROLLED = {f'left_{k}_joint' for k in (
    'shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw',
    'hand_thumb_0','hand_thumb_1','hand_thumb_2','hand_middle_0','hand_middle_1','hand_index_0','hand_index_1')}


def checked_rows(data, manifest, bank, screen_hash):
    if (data['schema']!='grasp_reset_screen_v1' or data['manifest']!=digest(manifest)
            or data['source']!=screen_hash):
        raise ValueError('Wrong reset screen or scene manifest')
    train = {c['case_id']:c for c in manifest['cases'] if c['split']=='train'}
    seen = set()
    rows = []
    for row in data['rows']:
        cid = row['case_id']
        c = train.get(cid)
        key = (row['stage'],row['scenario'])
        if not c or key in seen or (c['tree_id'],c['target_id'])!=(row['tree'],row['fruit']):
            raise ValueError('Non-training, duplicate or substituted reset')
        seen.add(key)
        parents = [s for s in bank['cases'][cid] if s['scenario_id']==row['scenario']]
        if len(parents)!=1 or digest(parents[0])!=row['parent']:
            raise ValueError('Reset parent changed')
        if row['passed'] is not True:
            continue
        if (row['attached'] is not True or row['touch'] is not False or row['grasp'] is not False
                or set(row['joints'])!=CONTROLLED or not all(map(math.isfinite,row['joints'].values()))):
            raise ValueError('Invalid screened pose')
        rows.append(row)
    return rows


def partition(rows):
    """Reserve the last passing formation scenario per fruit, across stance variants."""
    groups = defaultdict(list)
    for row in rows:
        if row['stage']=='formation':
            groups[row['tree'],row['fruit']].append(row)
    if not groups or min(map(len,groups.values()))<2:
        raise ValueError('Need both fit and reserved starts per fruit')
    reserved = [max(g,key=lambda r:r['scenario']) for _,g in sorted(groups.items())]
    return [r for r in rows if r not in reserved],reserved


def balanced(rows, seed, count):
    """One request per distinct fruit per block, cycling available stance/reset variants."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['tree'],row['fruit']].append(row)
    if not groups:
        raise ValueError('Empty training pool')
    rng = random.Random(seed)
    keys = sorted(groups)
    result = []
    for visit in range((count+len(keys)-1)//len(keys)):
        rng.shuffle(keys)
        for key in keys:
            g = groups[key]
            if visit%len(g)==0:
                rng.shuffle(g)
            result.append(g[visit%len(g)])
    return result[:count]


def formation_checkpoints(budget):
    """Prespecified frozen probes for the formation-only budgets."""
    if budget == 2048:
        return (0, 2048)
    if budget == 8192:
        return (2048, 4096, 8192)
    if budget == 16384:
        return (8192, 16384)
    if budget == 32768:
        return (2048, 4096, 8192, 16384, 32768)
    raise ValueError("Unknown formation pilot budget")


def pilot_binding(binding, path, manifest, bank, screen_hash, expected, *, progressive=False):
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('Curriculum bank hash mismatch')
    if binding['experiment_profile']!='pilot':
        raise ValueError('Formation diagnostic must use the pilot profile')
    # This exact formation-only artifact predates the corrected home-directed
    # backoff. Its formation computation was unchanged. Do not accept other old banks.
    if expected=='58c501470895be83a5024b7d66cbf07aa6139d0f99dcae4e7563c670239e3adc':
        screen_hash='5ce0f3044a21321b7fc18ed9d76c8cce2e0bed94a3cf87256522b438b10927d7'
    rows = checked_rows(json.loads(raw), manifest, bank, screen_hash)
    targets = {(c['tree_id'],c['target_id']) for c in manifest['cases'] if c['split']=='train'}
    if {(r['tree'],r['fruit']) for r in rows}!=targets or any(r['stage']!='formation' for r in rows):
        raise ValueError('Incomplete formation coverage')
    fit,reserved = partition(rows)
    if not progressive:
        points = formation_checkpoints(binding['transition_budget'])
        if any(n % binding.get('checkpoint_every', 1) for n in points):
            raise ValueError('Missing scheduled formation checkpoint')
        schedule = balanced(fit,binding['schedule_seed'],binding['episode_budget'])
        binding.update(training_case_ids=[r['case_id'] for r in schedule],
                       training_scenario_ids=[r['scenario'] for r in schedule])
    binding.update(curriculum=dict(schema='formation_pilot_v1',bank_sha256=expected,screen_sha256=screen_hash,
                       scheduler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       fit={r['scenario']:r['joints'] for r in fit},
                       reserved=[r['scenario'] for r in reserved]))


# Stage draws are made on reset only. Never cut a physical episode at a boundary.
STAGES = ('formation','approach','reach','nominal')
MIX = ((70,20,0,10),(30,50,10,10),(10,20,40,30),(0,0,0,100))


def progressive_binding(binding, path, manifest, bank, screen_hash, expected):
    """Use the original binding's schedule for nominal resets only."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('Backoff bank hash mismatch')
    # This exact formation-only artifact predates the corrected home-directed
    # backoff. Its formation computation was unchanged. Do not accept other old banks.
    if expected=='58c501470895be83a5024b7d66cbf07aa6139d0f99dcae4e7563c670239e3adc':
        screen_hash='5ce0f3044a21321b7fc18ed9d76c8cce2e0bed94a3cf87256522b438b10927d7'
    rows = checked_rows(json.loads(raw), manifest, bank, screen_hash)
    prior = binding['curriculum']
    fit = prior['fit']
    targets = {(c['tree_id'],c['target_id']) for c in manifest['cases'] if c['split']=='train'}
    pools = {k:[] for k in STAGES[:-1]}
    for c in manifest['cases']:
        if c['split']!='train':
            continue
        for s in bank['cases'][c['case_id']]:
            sid = s['scenario_id']
            if sid in fit:
                pools['formation'].append(dict(case_id=c['case_id'],tree=c['tree_id'],
                    fruit=c['target_id'],scenario=sid,joints=fit[sid]))
    for row in rows:
        if row['stage'] not in ('approach','reach'):
            raise ValueError('Unexpected backoff stage')
        if row['scenario'] not in prior['reserved']:
            pools[row['stage']].append({k:row[k] for k in ('case_id','tree','fruit','scenario','joints')})
    if any({(r['tree'],r['fruit']) for r in pool}!=targets for pool in pools.values()):
        raise ValueError('Missing training fruit in curriculum stage')
    prior.update(schema='grasp_progression_v1',backoff_sha256=expected,
                 backoff_source=screen_hash,pools=pools,weights=MIX)


# Joint schedule of objective and reset stage. Each letter costs one episode.
# A = acquisition, D = controlled detachment, F = full task.
REHEARSAL = (
    "Af Af Af Af Af Af Af Af Af Af",
    "Df Af Df Df Af Da Df Df Af Df",
    "Ff Df Af Fa Df Fn Fr Af Df Fa",
    "Fn Af Fn Fr Fn Df Fn Fa Fn Fn",
)
REHEARSAL_TASKS = {"A": "acquisition_v1", "D": "controlled_detach_v1", "F": "full_task"}
REHEARSAL_STAGES = dict(zip("farn", STAGES))


class ResetScheduler:
    def __init__(self, binding):
        self.spec = binding['curriculum']
        self.budget = binding['transition_budget']
        self.seed = binding['schedule_seed']
        self.used = defaultdict(int)
        self.by_quarter = [[0] * len(STAGES) for _ in MIX]
        self.schedules = {}
        self.nominal = list(zip(binding['training_case_ids'],binding['training_scenario_ids']))
        if self.spec['schema'] in ('grasp_progression_v1', 'end_to_end_v1', 'end_to_end_v2', 'end_to_end_v3', 'rehearsal_v1'):
            for stage,pool in self.spec['pools'].items():
                if stage == 'nominal':
                    continue
                self.schedules[stage] = balanced(pool,self.seed,len(self.nominal))

    def request(self, index, transitions):
        if not 0<=transitions<self.budget:
            raise ValueError('Outside transition budget')
        if self.spec['schema']=='formation_pilot_v1':
            cid,sid = self.nominal[index]
            return cid,sid,'formation',self.spec['fit'][sid]
        if self.spec['schema'] not in ('grasp_progression_v1', 'end_to_end_v1', 'end_to_end_v2', 'end_to_end_v3', 'rehearsal_v1'):
            raise ValueError('Unknown curriculum')
        quarter = 4*transitions//self.budget
        weights = self.spec['weights'][quarter]
        if self.spec['schema'] == 'rehearsal_v1':
            counts = self.by_quarter[quarter]
            code = self.spec['episode_cycles'][quarter].split()[sum(counts) % 10]
            self.objective = REHEARSAL_TASKS[code[0]]
            stage = REHEARSAL_STAGES[code[1]]
            counts[STAGES.index(stage)] += 1
        elif self.spec['schema'] in ('end_to_end_v1', 'end_to_end_v2', 'end_to_end_v3'):
            # Give the most underrepresented stage the next reset. This keeps
            # short prefixes balanced even when few long episodes fit a quarter.
            counts = self.by_quarter[quarter]
            n = sum(counts) + 1
            k = max(range(len(STAGES)), key=lambda i: n * weights[i] - 100 * counts[i])
            counts[k] += 1
            stage = STAGES[k]
        else:
            rng = random.Random(f'grasp:{self.seed}:{index}')
            stage = rng.choices(STAGES, weights=weights)[0]
        visit = self.used[stage]
        self.used[stage] += 1
        if stage=='nominal':
            cid,sid = self.nominal[visit]
            return cid,sid,stage,None
        row = self.schedules[stage][visit]
        return row['case_id'],row['scenario'],stage,row['joints']


# Immutable native screens. Their parent hashes include the original installation
# path. For a relocated bundle also require the exact derived manifest and bank,
# plus the path-independent hash of every screened training scenario below.
SCREENS = {
    "formation": "58c501470895be83a5024b7d66cbf07aa6139d0f99dcae4e7563c670239e3adc",
    "backoff": "5c319c5118f5e90fddb8b137fa05666a097cf2964b853461d0cd8c24d9a26f76",
}
TRAIN_RESETS = "8290302a7abb2565cd57477d93f6297455af2ff848bedda6e066698ff08d0362"


def end_to_end_binding(binding, manifest, bank, directory):
    """Bind only the screened v5 training population. Never modify the reset bank."""
    train = {c["case_id"]: c for c in manifest["cases"] if c["split"] == "train"}
    requests = {cid: [{k: v for k, v in s.items() if k != "parent_case_sha256"}
                      for s in bank["cases"][cid]] for cid in train}
    if digest(requests) != TRAIN_RESETS:
        raise ValueError("Screened training reset parameters changed")
    parents = {(cid, s["scenario_id"]): digest(s)
               for cid in train for s in bank["cases"][cid]}
    pools = {stage: [] for stage in STAGES}
    screens = {}
    for name, expected in SCREENS.items():
        raw = (directory / (name + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Changed curriculum screen: " + name)
        data = json.loads(raw)
        data["manifest"] = digest(manifest)
        for row in data["rows"]:
            row["parent"] = parents[row["case_id"], row["scenario"]]
        screens[name] = checked_rows(data, manifest, bank, data["source"])
    fit, reserved = partition(screens["formation"])
    excluded = {r["scenario"] for r in reserved}
    for row in fit + screens["backoff"]:
        if row["scenario"] not in excluded:
            pools[row["stage"]].append({k: row[k] for k in
                ("case_id", "tree", "fruit", "scenario", "joints")})
    for (cid, sid) in parents:
        if sid not in excluded:
            pools["nominal"].append(dict(case_id=cid, tree=train[cid]["tree_id"],
                fruit=train[cid]["target_id"], scenario=sid, joints=None))
    targets = {(c["tree_id"], c["target_id"]) for c in train.values()}
    if any({(r["tree"], r["fruit"]) for r in pool} != targets for pool in pools.values()):
        raise ValueError("Missing fruit in end-to-end curriculum")
    binding["curriculum"] = dict(schema="end_to_end_v1", weights=MIX, pools=pools,
        reserved=sorted(excluded), screen_hashes=SCREENS, training_resets_sha256=TRAIN_RESETS,
        scheduler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # The top-level schedule records the nominal stream, not the realized mix.
    nominal = balanced(pools["nominal"], binding["schedule_seed"], binding["episode_budget"])
    binding["training_case_ids"] = [r["case_id"] for r in nominal]
    binding["training_scenario_ids"] = [r["scenario"] for r in nominal]


def summarize_progression(rows):
    """Count realized exposure by reset quarter, including partial final episodes."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["curriculum_quarter"], row["curriculum_stage"]].append(row)
    return [dict(quarter=q, stage=stage, episodes=len(group),
                 controls=sum(r["controls"] for r in group),
                 attached_grasps=sum(r["longest_attached_grasp"] > 0 for r in group),
                 holds=sum(r["retention_success"] for r in group),
                 placements=sum(r["success"] for r in group),
                 physical_failures=sum(r["physical_failure"] for r in group),
                 **{k: sum(k in r["credited_milestones"] for r in group)
                    for k in ("detached", "carried", "released")})
            for (q, stage), group in sorted(groups.items())]
