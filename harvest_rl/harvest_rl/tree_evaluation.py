"""Offline aggregation of independently verified held-out tree reports.

Freeze TreeInventory before attempts; never edit feasible_ids after failures.
Example: TreeInventory('tree-1', 'family-1', ('apple-2', 'apple-7')).
Reports are caller-verified evidence references, NOT physical proof generated here.
For inference, each tree must be an independent family sample, declared before
attempts; repeated runs of one family do not count as independent observations.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TreeInventory:
    tree_id: str
    family_id: str
    feasible_ids: tuple[str, ...]
    unresolved_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.feasible_ids, tuple) or not isinstance(self.unresolved_ids, tuple):
            raise ValueError('Frozen fruit IDs must be tuples')
        ids = self.feasible_ids + self.unresolved_ids
        if (not isinstance(self.tree_id, str) or not self.tree_id
                or not isinstance(self.family_id, str) or not self.family_id
                or not self.feasible_ids
                or any(not isinstance(x, str) or not x for x in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('Require nonempty frozen feasible IDs and disjoint unresolved IDs')


@dataclass(frozen=True)
class TreeReport:
    tree_id: str
    deposited_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]
    named_task_success: bool
    evidence_reference: str
    reset_count: int = 0
    spill: bool = False
    safety_violation: bool = False

    def __post_init__(self):
        if (not isinstance(self.tree_id, str) or not self.tree_id
                or not isinstance(self.evidence_reference, str) or not self.evidence_reference
                or type(self.reset_count) is not int or self.reset_count < 0
                or any(type(x) is not bool for x in
                       (self.named_task_success, self.spill, self.safety_violation))):
            raise ValueError('Require independently verified evidence and explicit valid flags')
        for ids in (self.deposited_ids, self.retained_ids):
            if (not isinstance(ids, tuple) or any(not isinstance(x, str) or not x for x in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError('Duplicate/invalid physical fruit IDs cannot receive credit')


def aggregate_trees(inventories, reports, *, independent_family_samples=False):
    """Fixed-denominator descriptive rates; missing reports count as incomplete.

    The exact one-sided 95% binomial bound is supplied only for all-success
    independently sampled distinct families. Otherwise the bound is None.
    Fruit counts report verified final deposited-and-retained fruit in unreset
    runs, even when named tree success, safety, or spill checks fail. Whole-tree
    completion additionally requires every clean-run gate.
    Unresolved IDs block an unqualified all-tree claim, even if eligible fruit
    were all deposited. References must have been independently checked by the
    caller; a boolean here never establishes physical success.
    """
    inventories, reports = tuple(inventories), tuple(reports)
    if not inventories or type(independent_family_samples) is not bool:
        raise ValueError('Require a nonempty predeclared evaluation inventory')
    by_id = {x.tree_id: x for x in inventories}
    evidence = {r.tree_id: r for r in reports}
    if len(by_id) != len(inventories) or len(evidence) != len(reports):
        raise ValueError('Duplicate tree inventory/report')
    if set(evidence) - set(by_id):
        raise ValueError('Reports cannot introduce undeclared trees')
    rows = []
    for tree in inventories:
        report = evidence.get(tree.tree_id)
        feasible = set(tree.feasible_ids)
        if report is not None:
            allowed = feasible | set(tree.unresolved_ids)
            if (set(report.deposited_ids) | set(report.retained_ids)) - allowed:
                raise ValueError('Report contains undeclared fruit IDs')
        clean = bool(report and report.named_task_success and report.reset_count == 0
                     and not report.spill and not report.safety_violation)
        deposited = set(report.deposited_ids) if report else set()
        retained = set(report.retained_ids) if report else set()
        complete = clean and feasible <= deposited and feasible <= retained
        credited = len(feasible & deposited & retained) if report and report.reset_count == 0 else 0
        rows.append(dict(tree_id=tree.tree_id, family_id=tree.family_id,
                         feasible_count=len(feasible), retained_deposit_count=credited,
                         eligible_complete=complete, unresolved_ids=list(tree.unresolved_ids),
                         evidence_reference=report.evidence_reference if report else None))
    n = len(rows)
    successes = sum(r['eligible_complete'] for r in rows)
    unresolved = sum(len(r['unresolved_ids']) for r in rows)
    distinct = len({t.family_id for t in inventories}) == n
    iid = independent_family_samples and distinct
    bound = math.exp(math.log(.05) / n) if iid and successes == n else None
    fruit_count = sum(r['feasible_count'] for r in rows)
    retained_count = sum(r['retained_deposit_count'] for r in rows)
    return dict(schema='held_out_tree_evaluation_v1', tree_count=n,
                completed_tree_count=successes, eligible_completion_rate=successes/n,
                feasible_fruit_count=fruit_count, retained_deposit_count=retained_count,
                retained_deposit_rate=retained_count/fruit_count,
                unresolved_count=unresolved, independent_family_samples=iid,
                eligible_completion_lower95=bound,
                unqualified_all_tree_completion=successes == n and unresolved == 0,
                rows=rows, physical_evidence_verified_by_aggregator=False)
