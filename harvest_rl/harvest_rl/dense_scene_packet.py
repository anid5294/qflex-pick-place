"""Pure, opt-in OrchardBench full-inventory export; never starts a simulator.

All source apples become runtime rigid bodies. The derived tree removes only the
baked fruit/stem groups; wood, collision and foliage blocks remain byte-identical.
Feasibility is explicitly unresolved unless separately evidenced before outcomes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _group_span(text, name):
    # Pinned exporter emits these exact direct-child groups. Reject unknown
    # formats rather than applying an unbounded search/replace to geometry.
    pattern = re.compile(r'^    def "'+re.escape(name)+r'"\s*\n    \{', re.MULTILINE)
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError('Require exactly one direct tree group: '+name)
    start = matches[0].start()
    opening = text.index('{', matches[0].start(), matches[0].end())
    depth, quoted, escaped, comment = 0, False, False, False
    for index in range(opening, len(text)):
        char = text[index]
        if comment:
            if char == '\n': comment = False
            continue
        if quoted:
            if escaped: escaped = False
            elif char == '\\': escaped = True
            elif char == '"': quoted = False
            continue
        if char == '#': comment = True
        elif char == '"': quoted = True
        elif char == '{': depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                end = index+1
                if text[end:end+1] == '\n': end += 1
                return start, end
    raise ValueError('Unbalanced USDA group: '+name)


def strip_baked_fruit(text):
    """Delete baked apples AND their duplicate stems, no wood/collider edits."""
    if not text.startswith('#usda 1.0') or 'defaultPrim = "Tree"' not in text:
        raise ValueError('Require pinned text USDA Tree export')
    protected = {name: text[slice(*_group_span(text, name))]
                 for name in ('Wood', 'Colliders', 'Leaves')}
    spans = [_group_span(text, name) for name in ('VisualFruit', 'VisualStems')]
    for start, end in sorted(spans, reverse=True):
        text = text[:start]+text[end:]
    if re.search(r'^    def "Visual(?:Fruit|Stems)"', text, re.MULTILINE):
        raise ValueError('Duplicate baked fruit/stems remain')
    for name, original in protected.items():
        if text[slice(*_group_span(text, name))] != original:
            raise ValueError('Non-fruit scene geometry changed: '+name)
    # References in this pinned tree were exclusively the removed apple visuals.
    # A new referenced source must be handled explicitly, not silently omitted.
    if re.search(r'@[^@]+@', text):
        raise ValueError('Unexpected derived-tree external asset dependency')
    return text


def _finite_vector(value, n, name):
    if len(value) != n or any(type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError('Invalid '+name)
    return tuple(float(x) for x in value)


def load_dense_inventory(tree_json, half_extents_json, *, feasibility=None):
    """All canonical fruit, preserving branch identity, anchors, mass and strength.

    Physical YCB centres use the existing load_fruit convention (top at the end
    of the authentic stem). Raw source centres remain recorded alongside them.
    This does not move an initialized object or alter any branch attachment.
    """
    tree_path = Path(tree_json)
    tree = json.loads(tree_path.read_text())
    if tree.get('schema') != 'orchardbench_tree_v1' or tree.get('units') != 'm' or tree.get('up_axis') != 'Z':
        raise ValueError('Require authentic metre/Z-up OrchardBench source')
    half = _finite_vector(json.loads(Path(half_extents_json).read_text())['half_extents_m'], 3, 'apple extents')
    if min(half) <= 0:
        raise ValueError('Positive apple extents required')
    branches = {int(branch['id']) for branch in tree['branches']}
    fruits = tree['fruits']
    ids = [fruit['id'] for fruit in fruits]
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Require unique nonempty canonical fruit inventory')
    feasibility = feasibility or {}
    if set(feasibility)-{str(i) for i in ids}:
        raise ValueError('Feasibility names unknown fruit')
    result = []
    for raw in sorted(fruits, key=lambda f: f['id']):
        if type(raw['parent_branch_id']) is not int or raw['parent_branch_id'] not in branches:
            raise ValueError('Fruit missing its authentic branch')
        anchor = _finite_vector(raw['anchor'], 3, 'branch anchor')
        source_center = _finite_vector(raw['center'], 3, 'source centre')
        down = tuple(c-a for c,a in zip(source_center, anchor))
        length = math.sqrt(sum(x*x for x in down))
        # Existing physical apple/stem orientation is vertical. Fail closed if
        # future assets need quaternion-oriented apples/cylinders.
        if length <= 0 or abs(down[0]) > 1e-8 or abs(down[1]) > 1e-8 or down[2] >= 0:
            raise ValueError('Only authentic vertical attached stems supported')
        stem = raw['stem']
        values = [stem[k] for k in ('length', 'mass_kg', 'break_force_n')]
        if any(type(x) not in (int,float) or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError('Invalid physical stem parameters')
        center = tuple(a+v/length*(stem['length']+half[2]) for a,v in zip(anchor,down))
        classification = feasibility.get(str(raw['id']), {'status':'unresolved', 'evidence':None})
        if classification.get('status') not in ('feasible','infeasible','unresolved'):
            raise ValueError('Unknown feasibility status')
        if classification['status'] != 'unresolved':
            evidence = classification.get('evidence')
            if not isinstance(evidence,dict) or set(('path','sha256'))-set(evidence):
                raise ValueError('Classification needs actual pre-outcome geometry evidence')
            if sha256(evidence['path']) != evidence['sha256']:
                raise ValueError('Feasibility evidence hash mismatch')
            proof=json.loads(Path(evidence['path']).read_text())
            if (proof.get('target_id') != str(raw['id']) or proof.get('source_tree_sha256') != sha256(tree_path)
                    or proof.get('status') != classification['status']
                    or proof.get('includes_neighbor_fruit') is not True
                    or proof.get('includes_camera_housings') is not True
                    or not proof.get('stationary_stance')):
                raise ValueError('Evidence does not bind dense target/stance/collision geometry')
        result.append(dict(target_id=str(raw['id']), tree_id=tree['tree_id'], fruit_id=raw['id'],
            parent_branch_id=raw['parent_branch_id'], source_fruit=raw,
            fruit=dict(id=raw['id'],center=center,anchor=anchor,half_extents=half,radius=sum(half)/3,
                       mass=stem['mass_kg'],stem_length=stem['length'],stem_break_force=stem['break_force_n']),
            feasibility=classification))
    return result


def _apple_closure(path):
    root = Path(path).resolve().parent
    pending = [Path(path).resolve()]
    result = {}
    while pending:
        item = pending.pop()
        if item in result:
            continue
        if not item.is_relative_to(root) or not item.is_file():
            raise ValueError('Missing/escaping apple asset dependency: '+str(item))
        result[item] = item.read_bytes()
        if item.suffix in ('.usda','.usd'):
            try: text=result[item].decode('utf-8')
            except UnicodeDecodeError as exc:
                raise ValueError('Binary USD needs explicit asset closure inspection') from exc
            for ref in re.findall(r'@([^@]+)@',text):
                if '://' in ref or Path(ref).is_absolute():
                    raise ValueError('Require private relative apple asset closure')
                pending.append((item.parent/ref).resolve())
    return root,result


def prepare_dense_packet(tree_json, tree_usda, apple_usd, half_extents_json, output_dir, *, feasibility=None):
    """Write new files exclusively; source assets/checkpoints are never mutated."""
    output = Path(output_dir)
    # Validate all source data before creating an output directory.
    inventory = load_dense_inventory(tree_json,half_extents_json,feasibility=feasibility)
    raw_usd=Path(tree_usda).read_bytes()
    derived=strip_baked_fruit(raw_usd.decode('utf-8')).encode('utf-8')
    apple_root,closure=_apple_closure(apple_usd)
    output.mkdir(parents=True, exist_ok=False)
    tree_out=output/'tree_without_fruit.usda'
    tree_out.write_bytes(derived)
    files={}
    for source,data in closure.items():
        destination=output/'apple'/source.relative_to(apple_root)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(data)
        files[str(destination.relative_to(output))]=hashlib.sha256(data).hexdigest()
    files[tree_out.name]=sha256(tree_out)
    for source,name in ((tree_json,'source_tree.json'),(half_extents_json,'half_extents.json')):
        destination=output/name
        destination.write_bytes(Path(source).read_bytes())
        files[name]=sha256(destination)
    inv_path=output/'inventory.json'
    inv_path.write_text(json.dumps(inventory,indent=2,allow_nan=False)+'\n')
    files[inv_path.name]=sha256(inv_path)
    manifest=dict(schema='dense_orchard_scene_packet_v1', tree_id=inventory[0]['tree_id'],
        source_files={str(Path(p).resolve()):sha256(p) for p in (tree_json,tree_usda,apple_usd,half_extents_json)},
        source_tree_json=str((output/'source_tree.json').resolve()),
        tree_usd=str(tree_out.resolve()),apple_usd=str((output/'apple'/Path(apple_usd).name).resolve()),
        inventory=inventory, fruit_count=len(inventory),
        feasible_ids=[row['target_id'] for row in inventory if row['feasibility']['status']=='feasible'],
        infeasible_ids=[row['target_id'] for row in inventory if row['feasibility']['status']=='infeasible'],
        unresolved_ids=[row['target_id'] for row in inventory if row['feasibility']['status']=='unresolved'],
        frozen_before_policy_outcomes=True, actual_initialized_state=None,
        eligibility_complete=False, native_runtime_validated=False,
        independent_fruit_collisions_required=True, deposited_fruit_remain_dynamic=True,
        files=files)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return manifest
