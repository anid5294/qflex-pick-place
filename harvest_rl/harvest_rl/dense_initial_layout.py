"""Offline collision-clear fruit generation on unchanged OrchardBench branches.

Versioned source generation, never a runtime pose writer or reach optimizer.
All IDs/mass/stem thresholds remain. Attachments are points on real segments.
Upright YCB boxes enclose all authored fruit vertices; max-radius branch capsules
contain the authored wood convex hulls. Clearances are conservative model tests.
"""
import copy,hashlib,json,math
NUMERIC_PADDING_M=1e-6

def segment_box_distance(start,end,low,high):
    direction=[b-a for a,b in zip(start,end)];breaks={0.,1.}
    for a,d,lo,hi in zip(start,direction,low,high):
        if d:
            for bound in (lo,hi):
                t=(bound-a)/d
                if 0<t<1:breaks.add(t)
    times=sorted(breaks)
    def squared(t):return sum(max(lo-(a+t*d),0.,a+t*d-hi)**2 for a,d,lo,hi in zip(start,direction,low,high))
    best=min(squared(t) for t in times)
    for left,right in zip(times,times[1:]):
        mid=(left+right)/2;aa=bb=0.
        for a,d,lo,hi in zip(start,direction,low,high):
            x=a+mid*d
            offset=a-lo if x<lo else a-hi if x>hi else None
            if offset is not None:aa+=d*d;bb+=d*offset
        if aa:best=min(best,squared(max(left,min(right,-bb/aa))))
    return math.sqrt(max(0.,best))

def box(center,half):return ([c-h-NUMERIC_PADDING_M for c,h in zip(center,half)],[c+h+NUMERIC_PADDING_M for c,h in zip(center,half)])
def box_distance(first,second):return math.sqrt(sum(max(0.,a-d,c-b)**2 for a,b,c,d in zip(first[0],first[1],second[0],second[1])))
def capsule_gap(center,half,branch):
    return segment_box_distance(branch['start'],branch['end'],*box(center,half))-max(branch['radius_start'],branch['radius_end'])-NUMERIC_PADDING_M
def physical_center(anchor,length,half):return [anchor[0],anchor[1],anchor[2]-length-half[2]]

def minimum_assignment(cost):
    """Deterministic square minimum-cost matching, independent of policy/reach."""
    n=len(cost)
    if any(len(row)!=n or any(not math.isfinite(x) for x in row) for row in cost):raise ValueError('Finite square assignment required')
    u=[0.]*(n+1);v=[0.]*(n+1);p=[0]*(n+1);way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;minimum=[math.inf]*(n+1);used=[False]*(n+1)
        while True:
            used[j0]=True;i0=p[j0];delta=math.inf;j1=0
            for j in range(1,n+1):
                if used[j]:continue
                value=cost[i0-1][j-1]-u[i0]-v[j]
                if value<minimum[j]:minimum[j]=value;way[j]=j0
                if minimum[j]<delta:delta=minimum[j];j1=j
            for j in range(n+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minimum[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    result=[0]*n
    for j in range(1,n+1):result[p[j]-1]=j-1
    return result

def compatible(a,b,half,margin):
    if box_distance(box(a['center'],half),box(b['center'],half))<margin:return False
    for first,second in ((a,b),(b,a)):
        bottom=[second['anchor'][0],second['anchor'][1],second['anchor'][2]-second['stem_length']]
        if segment_box_distance(second['anchor'],bottom,*box(first['center'],half))-.003-NUMERIC_PADDING_M<margin:return False
    return True

def make_clear_layout(tree,half,*,margin=.005,obstacles=(),minimum_fruit_bottom=.405,max_search_nodes=5000):
    if len(half)!=3 or min(half)<=0 or not 0<margin<=.02:raise ValueError('Invalid geometry clearance')
    branches={b['id']:b for b in tree['branches']};fruits=sorted(tree['fruits'],key=lambda f:f['id'])
    if len({f['id'] for f in fruits})!=len(fruits):raise ValueError('Duplicate source inventory')
    lengths={f['stem']['length'] for f in fruits}
    if len(lengths)!=1:raise ValueError('This bounded recipe requires the existing uniform stem-length inventory')
    length=next(iter(lengths));rejected={'wood':0,'ground':0,'robot_basket':0};pool=[]
    def candidate(parent,anchor,origin):
        branch=branches[parent];direction=[b-a for a,b in zip(branch['start'],branch['end'])];length2=sum(x*x for x in direction)
        if length2<=0:raise ValueError('Degenerate source attachment branch')
        parameter=sum((x-a)*d for x,a,d in zip(anchor,branch['start'],direction))/length2
        if not -1e-9<=parameter<=1+1e-9 or math.dist(anchor,[a+parameter*d for a,d in zip(branch['start'],direction)])>1e-8:
            raise ValueError('Source attachment is not on its declared branch')
        c=dict(parent_branch_id=parent,anchor=list(anchor),center=physical_center(anchor,length,half),stem_length=length,origin=origin)
        if c['center'][2]-half[2]<minimum_fruit_bottom:rejected['ground']+=1;return None
        if min(capsule_gap(c['center'],half,b) for b in branches.values())<margin:rejected['wood']+=1;return None
        if any(box_distance(box(c['center'],half),(o['min'],o['max']))<margin for o in obstacles):rejected['robot_basket']+=1;return None
        bottom=[anchor[0],anchor[1],anchor[2]-length]
        if any(segment_box_distance(anchor,bottom,o['min'],o['max'])-.003-NUMERIC_PADDING_M<margin for o in obstacles):rejected['robot_basket']+=1;return None
        return c
    original={}
    for f in fruits:
        c=candidate(f['parent_branch_id'],f['anchor'],'original')
        if c is not None:original[f['id']]=c
    selected={}
    # Source-ID ordering, no actor outcome or reach objective.
    for f in fruits:
        c=original.get(f['id'])
        if c is not None and all(compatible(c,o,half,margin) for o in selected.values()):selected[f['id']]=c
    kept=set(selected);parents={b['parent_id'] for b in branches.values()}
    seen=set()
    for b in sorted(branches.values(),key=lambda b:(b['id'] in parents,b['id'])):
        for t in (1.,.75,.5,.25):
            anchor=[a+t*(z-a) for a,z in zip(b['start'],b['end'])];key=tuple(round(x,12) for x in anchor)
            if key in seen:continue
            seen.add(key);c=candidate(b['id'],anchor,'branch_parameter')
            if c is not None:c['branch_parameter']=t;pool.append(c)
    remaining=[f for f in fruits if f['id'] not in kept];nodes=0
    def assign(index):
        nonlocal nodes
        if index==len(remaining):return True
        if nodes>=max_search_nodes:return False
        f=remaining[index];choices=sorted(pool,key=lambda c:(c['parent_branch_id']!=f['parent_branch_id'],math.dist(c['anchor'],f['anchor']),c['parent_branch_id'],c['branch_parameter']))
        for c in choices:
            if not all(compatible(c,o,half,margin) for o in selected.values()):continue
            nodes+=1;selected[f['id']]=c
            if assign(index+1):return True
            del selected[f['id']]
            if nodes>=max_search_nodes:break
        return False
    if not assign(0):raise ValueError(f'Bounded layout unresolved: kept={len(kept)}, static_clear_candidates={len(pool)}, nodes={nodes}; no fruit dropped')
    # Identity allocation is global, so late source IDs are not pushed to distant
    # sites merely because earlier IDs consumed nearby candidates. Geometry and
    # number of sites do not change; no robot/policy objective is introduced.
    slots=[selected[f['id']] for f in remaining]
    assignment=minimum_assignment([[math.dist(f['anchor'],c['anchor'])**2 for c in slots] for f in remaining])
    for f,index in zip(remaining,assignment):selected[f['id']]=slots[index]
    generated=copy.deepcopy(tree);generated['tree_id']=tree['tree_id']+'__physical_clearance_v1'
    from .mounted_basket_verifier import rotate
    changes=[]
    for f in generated['fruits']:
        c=selected[f['id']];b=branches[c['parent_branch_id']];q=b['frame_xyzw'];inverse=(-q[0],-q[1],-q[2],q[3])
        old=copy.deepcopy(f);f['parent_branch_id']=c['parent_branch_id'];f['anchor']=c['anchor'];f['center']=[*c['anchor'][:2],c['anchor'][2]-f['stem']['length']-f['radius']]
        def local(position):return dict(position=list(rotate(inverse,tuple(x-y for x,y in zip(position,b['start'])))),orientation_xyzw=list(inverse))
        f['anchor_parent_local']=local(f['anchor']);f['center_parent_local']=local(f['center'])
        changes.append(dict(fruit_id=f['id'],retained_original_attachment=f['id'] in kept,original=old,generated=copy.deepcopy(f),physical_center_m=c['center'],attachment_origin=c['origin'],branch_parameter=c.get('branch_parameter')))
    recipe=dict(schema='orchardbench_physical_clearance_layout_v1',source_tree_id=tree['tree_id'],derived_tree_id=generated['tree_id'],fruit_count=len(fruits),retained_original_attachments=len(kept),candidate_count=len(pool),search_nodes=nodes,clearance_m=margin,physical_half_extents_m=list(half),minimum_fruit_bottom_m=minimum_fruit_bottom,rejected_candidates=rejected,selection='Geometry only; bounded packing followed by minimum total squared original-anchor displacement; no robot/policy/reach outcome',changes=changes,wood_leaves_branches_unchanged=True,thresholds_masses_stem_lengths_unchanged=True,native_validated=False)
    generated['source']=copy.deepcopy(generated.get('source',{}));generated['source']['notes']='Explicit derived physical-clearance fruit layout on unchanged OrchardBench tree; original canonical placement retained in recipe, not unmodified source placement.'
    recipe['numeric_padding_m']=NUMERIC_PADDING_M
    generated['source']['physical_layout_recipe_sha256']=hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return generated,recipe

def validate_layout(tree,half,*,margin=.005,obstacles=(),minimum_fruit_bottom=.405):
    rows=[dict(parent_branch_id=f['parent_branch_id'],anchor=f['anchor'],center=physical_center(f['anchor'],f['stem']['length'],half),stem_length=f['stem']['length']) for f in tree['fruits']]
    branches={b['id']:b for b in tree['branches']};failures=[];gaps=[]
    for f,c in zip(tree['fruits'],rows):
        b=branches[c['parent_branch_id']];v=[z-a for a,z in zip(b['start'],b['end'])];length=sum(x*x for x in v);t=sum((x-a)*d for x,a,d in zip(c['anchor'],b['start'],v))/length
        residual=math.dist(c['anchor'],[a+t*d for a,d in zip(b['start'],v)])
        if residual>1e-8 or not -1e-9<=t<=1+1e-9:failures.append(['attachment',f['id']])
        if c['center'][2]-half[2]<minimum_fruit_bottom:failures.append(['ground',f['id']])
        gap=min(capsule_gap(c['center'],half,b) for b in branches.values());gaps.append(gap)
        if gap<margin-1e-10:failures.append(['wood',f['id'],gap])
        if any(box_distance(box(c['center'],half),(o['min'],o['max']))<margin-1e-10 for o in obstacles):failures.append(['robot_basket',f['id']])
        bottom=[c['anchor'][0],c['anchor'][1],c['anchor'][2]-c['stem_length']]
        if any(segment_box_distance(c['anchor'],bottom,o['min'],o['max'])-.003-NUMERIC_PADDING_M<margin-1e-10 for o in obstacles):failures.append(['stem_robot_basket',f['id']])
    for i,a in enumerate(rows):
        for j,b in enumerate(rows[:i]):
            if not compatible(a,b,half,margin-1e-10):failures.append(['fruit_or_cross_stem',tree['fruits'][i]['id'],tree['fruits'][j]['id']])
    return dict(fruit_count=len(rows),branch_pairs=len(rows)*len(branches),fruit_pairs=len(rows)*(len(rows)-1)//2,cross_stem_pairs=len(rows)*(len(rows)-1),fruit_robot_basket_pairs=len(rows)*len(obstacles),stem_robot_basket_pairs=len(rows)*len(obstacles),attachment_checks=len(rows),minimum_wood_clearance_lower_bound_m=min(gaps),failures=failures,passed=not failures,scope='Conservative upright fruit AABB/wood max-radius capsule/fruit and cross-stem geometry; no native initialization/reach claim')
