"""Budget/reservation regressions for the Qflex continuation, without Isaac."""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('pilot',Path(__file__).resolve().parents[1]/'scripts/train_qflex_pilot.py')
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)


class PilotBudgetTests(unittest.TestCase):
    def setUp(self):self.state=pilot.PilotState(0,clock=lambda:0)

    def test_smoke_failure_is_carried_and_third_failure_stops(self):
        self.assertEqual(self.state.data['cumulative_task_failures'],1)
        for _ in range(2):
            self.state.reserve('step')
            self.state.complete_step(dict(task_failure=True,retained_extraction=False))
        self.assertEqual(self.state.stop_reason(),'human_inspection_required_three_failures')
        with self.assertRaises(RuntimeError):self.state.reserve('start')
        with self.assertRaises(RuntimeError):self.state.reserve('update')

    def test_failed_operation_reservation_cannot_be_retried(self):
        self.state.reserve('step')
        self.assertEqual(self.state.data['reserved_transitions'],1)
        self.assertEqual(self.state.data['transitions'],0)
        with self.assertRaises(RuntimeError):self.state.reserve('step')
        self.assertEqual(self.state.data['pending'],'step')

    def test_episode_and_update_budget(self):
        self.state.data.update(starts=8,reserved_updates=16)
        self.assertEqual(self.state.stop_reason(new_episode=True),'episode_start_budget')
        with self.assertRaises(RuntimeError):self.state.reserve('update')

    def test_reserve_finalization_time_and_extra_startup_time(self):
        self.state.clock=lambda:520
        self.assertEqual(self.state.stop_reason(new_episode=True),'collection_deadline')
        self.assertIsNone(self.state.stop_reason())
        self.state.clock=lambda:555
        self.assertEqual(self.state.stop_reason(),'collection_deadline')

    def test_last_batch_can_update_without_collecting_more_steps(self):
        self.state.data['transitions']=512
        self.assertEqual(self.state.stop_reason(),'transition_budget')
        with self.assertRaises(RuntimeError):self.state.reserve('step')
        self.state.reserve('update')
        self.assertEqual(self.state.data['reserved_updates'],1)

    def test_retention_stops_for_real_full_harvest_review(self):
        self.state.reserve('step');self.state.complete_step(dict(task_failure=False,retained_extraction=True))
        self.assertEqual(self.state.stop_reason(),'retained_extraction_for_full_harvest_review')
        self.assertEqual(self.state.data['verified_harvests'],0)

if __name__=='__main__':unittest.main()
