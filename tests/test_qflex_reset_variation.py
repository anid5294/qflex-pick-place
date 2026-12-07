"""Reset pairing, range enforcement, input integrity; no simulator."""
import copy
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

SOURCE=Path(__file__).resolve().parents[1]/"harvest_rl/harvest_rl/training/qflex_reset_variation.py"
spec=importlib.util.spec_from_file_location("reset_variation_test",SOURCE)
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


class VariationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.review=dict(initial_case=dict(joint_positions={"left_shoulder_pitch_joint":0.,"left_hand_index_0_joint":0.,"right_elbow_joint":0.},policy_home_joint_positions={"home":0.}),
            robot_stance=dict(position_m=[0.,0.,.8],orientation_xyzw=[0.,0.,0.,1.]))
        self.asset=dict(inventory=[dict(target_id="0",fruit=dict(stem_break_force=20.))])
        for name,data in (("review",self.review),("asset",self.asset)):
            (root/(name+".json")).write_text(json.dumps(data))
        self.case=dict(case_id="a",native=dict(review_path=str(root/"review.json"),asset_manifest_path=str(root/"asset.json")),reset_seed=42)
        self.row=dict(case_id="a",parent_case_sha256=M.digest(self.case),scenario_id="a_r0",reset_seed=123,
            joint_positions={"left_shoulder_pitch_joint":.01,"left_hand_index_0_joint":.005,"right_elbow_joint":0.},
            position_m=[.005,-.005,.8],yaw_deg=.5,stem_break_forces_n={"0":21.},
            screen=dict(samples=33,path_clear=True,minimum_wood_gap_m=.01,minimum_hand_basket_gap_m=.002))

    def test_pairing_cycles_cover_scenarios_independent_of_policy(self):
        bank=dict(cases={"a":[dict(self.row,scenario_id=str(i)) for i in range(3)]})
        cold=[M.choose_training(bank,"a",i,7)["scenario_id"] for i in range(9)]
        warm=[M.choose_training(bank,"a",i,7)["scenario_id"] for i in range(9)]
        self.assertEqual(cold,warm)
        for i in range(0,9,3):self.assertEqual(set(cold[i:i+3]),{"0","1","2"})

    def test_resolved_reset_changes_pose_and_strength_not_home_or_sources(self):
        rv,asset,seed=M.resolve_inputs(self.case,self.row)
        self.assertEqual(seed,123)
        self.assertEqual(rv["initial_case"]["joint_positions"],self.row["joint_positions"])
        self.assertEqual(rv["initial_case"]["policy_home_joint_positions"],self.review["initial_case"]["policy_home_joint_positions"])
        self.assertEqual(asset["inventory"][0]["fruit"]["stem_break_force"],21.)
        self.assertEqual(json.loads(Path(self.case["native"]["asset_manifest_path"]).read_text()),self.asset)

    def test_unsafe_or_unpaired_inputs_are_rejected(self):
        for field,value in (("yaw_deg",2.),("position_m",[.02,0.,.8]),("stem_break_forces_n",{"0":24.}),
                            ("joint_positions",{**self.row["joint_positions"],"right_elbow_joint":.01}),
                            ("parent_case_sha256","wrong")):
            row=copy.deepcopy(self.row);row[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                M.validate_scenario(self.case,self.review,self.asset,row)

    def test_bank_bytes_are_bound_to_the_manifest(self):
        bank=dict(policy=M.POLICY,cases={"a":[self.row]})
        path=Path(self.tmp.name)/"bank.json"
        path.write_text(json.dumps(bank))
        manifest=dict(cases=[self.case],reset_variation=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        self.assertEqual(M.load_bank(manifest,require_native=False),bank)
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError,"bank changed"):
            M.load_bank(manifest,require_native=False)


if __name__=="__main__":unittest.main()
