"""Frozen legacy-anchor wood context; shared geometry features, no pose writes."""
import hashlib,json
from pathlib import Path

def context_from_case(case,spec_path,pool):
    """Resolve authentic source parent by tree instance, never an ambiguous branch ID."""
    from ..orchard_cases import transform_point
    spec=json.loads(Path(spec_path).read_text());pool=Path(pool);target=case['metadata']['target_tree_instance_id'];offset=0;source_files={};parent=None
    for instance in spec['trees']:
        asset=instance['asset_id'];source=case['metadata']['source_assets'][asset];path=pool/source['canonical_path']
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        if h!=source['canonical_sha256']:raise ValueError('Changed source tree')
        source_files[str(path.resolve())]=h;tree=json.loads(path.read_text())
        if instance['instance_id']==target:
            fruit=next(f for f in tree['fruits'] if int(f['id'])==int(case['fruit'].id))
            indices=[i for i,b in enumerate(tree['branches']) if b['id']==fruit['parent_branch_id']]
            if len(indices)!=1:raise ValueError('Unique source parent required')
            parent=offset+indices[0];branch=tree['branches'][indices[0]];world=case['branches'][parent];scale=spec['parameters'].get('tree_scale',1.)
            for key in ('start','end'):
                if list(world[key])!=list(transform_point(branch[key],instance['position'],instance['yaw_deg'],scale)):raise ValueError('Parent world transform differs')
        offset+=len(tree['branches'])
    if parent is None or offset!=len(case['branches']):raise ValueError('Unknown target or branch population')
    value=dict(schema='legacy_anchor_geometry10_v1',spec_sha256=case['metadata']['spec_sha256'],target_instance=target,fruit_id=case['fruit'].id,fruit_center=list(case['fruit'].center),parent_branch_index=parent,branches=case['branches'],policy_yaw_degrees=case['metadata']['policy_frame_yaw_deg'],source_files=source_files,robot_prim_path='/World/envs/env_0/Robot',actual_bounds=None)
    return json.loads(json.dumps(value))

def checked_context(path,expected_sha):
    if not expected_sha or hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected_sha:raise ValueError('Changed legacy geometry context')
    value=json.loads(Path(path).read_text())
    if value.get('schema')!='legacy_anchor_geometry10_v1' or value.get('actual_bounds') is not None:raise ValueError('Require frozen unmeasured legacy context')
    return value

class LegacyGeometryPolicy:
    """72D hybrid input facade; learned actor always receives real82D inputs."""
    observation_dim=72
    action_dim=14
    def __init__(self,env,policy,context,actor_bounds):
        if policy.observation_dim!=82 or policy.action_dim!=14:raise ValueError('Geometry82 actor required')
        if (env.num_envs!=1 or int(env.cfg.fruit.id)!=int(context['fruit_id'])
                or list(env.cfg.fruit.center)!=context['fruit_center']
                or json.dumps(env.cfg.case_branches,sort_keys=True)!=json.dumps(context['branches'],sort_keys=True)
                or env.cfg.policy_frame_yaw_deg!=context['policy_yaw_degrees']):raise ValueError('Legacy geometry/env binding mismatch')
        self.env,self.policy,self.context,self.bounds=env,policy,context,actor_bounds;self.last_augmented=None
    def __call__(self,observations):
        from .dense_geometry_observations import append_link_geometry
        self.last_augmented=append_link_geometry(self.env,observations,self.context['branches'],self.context['parent_branch_index'],self.bounds,self.context['robot_prim_path'])
        return self.policy(self.last_augmented)
