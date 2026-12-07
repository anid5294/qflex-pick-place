"""Training-only native collision accounting; no physics or task redefinition."""
import copy
import hashlib
import json
from pathlib import Path

PROTOCOL = dict(
    schema='native_training_collision_v1',
    response='terminate_training_episode_as_task_failure',
    terminal_reward=-10.0,
    bootstrap_on_collision=False,
    unexpected_force_threshold_n=0.01,
    unexpected_penetration_m=1e-5,
    retain_native_report_and_identity_map=True,
    sensor_or_identity_error='stop_pilot_no_retry',
    physical_named_harvest_criteria='unchanged',
    self_collisions_enabled=False,
    no_action_after_terminal=True,
)


def collision_protocol():
    return copy.deepcopy(PROTOCOL)


VALIDATION_FILES=(
    'harvest_rl/training/pilot_env.py','harvest_rl/training/pilot_collision.py',
    'harvest_rl/training/pilot_loop.py','harvest_rl/training/enabled_collision_audit.py',
    'harvest_rl/mounted_contact_reports.py','scripts/train_acquisition_pilot.py',
    'scripts/validate_pilot_collision.py','harvest_rl/orchard_env.py',
    'harvest_rl/orchard_env_cfg.py','harvest_rl/pluck/env.py',
    'harvest_rl/pluck/env_cfg.py','harvest_rl/robot.py','harvest_rl/orchard_cases.py',
)


def validation_sources():
    root=Path(__file__).resolve().parents[2]
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in VALIDATION_FILES}


def require_native_validation(reference):
    if not isinstance(reference,dict) or not reference.get('path') or not reference.get('sha256'):
        raise ValueError('Measured native training collision validation is required')
    path=Path(reference['path'])
    if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=reference['sha256']:
        raise ValueError('Native collision validation path/hash mismatch')
    record=json.loads(path.read_text())
    required=dict(schema='native_training_collision_validation_v1',diagnostic_passed=True,
        case_id='seed67_stance0_resetclearance_v1',native_collision=True,
        actual_initialization_verified=True,returned_terminated=True,returned_truncated=False,
        pre_reset_outcome='task_failure',collision_reward=-10.0,collision_bootstrap=False,
        intended_camera_B11_contact_verified=True,terminal_observations_finite=True,
        actor_dim=72,critic_dim=78,collected_ppo_transitions=0,optimizer_updates=0,
        checkpoint_sha256='986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943')
    if (any(type(record.get(k)) is not type(v) or record[k]!=v for k,v in required.items())
            or type(record.get('control_steps')) is not int or not 1<=record['control_steps']<=15
            or type(record.get('noncontact_intervals')) is not int or record['noncontact_intervals']<1
            or record.get('source_sha256')!=validation_sources()):
        raise ValueError('Native collision termination/observation/source contract not validated')
    evidence=record.get('evidence_sha256',{})
    expected=('native.jsonl','native.metadata.json','native.identities.json','native.summary.json',
              'initialization.json','steps.jsonl','capture_manifest.json')
    if set(evidence)!={'result/'+name for name in expected}:
        raise ValueError('Complete retained native collision evidence required')
    for name,digest in evidence.items():
        if hashlib.sha256((path.parent/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Retained native collision evidence changed')
    return record
