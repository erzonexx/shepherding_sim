import unittest
import numpy as np
from shepherding.configuration import ScenarioConfig
from shepherding.simulation import Simulation


class InterventionTests(unittest.TestCase):
    def api(self):
        from shepherding.controllers.candidates import Candidate, FiniteCandidateGenerator
        from shepherding.intervention import PairedScore, assess_advantage, candidate_error
        from shepherding.world_model import KnownModelWorldModel
        return Candidate, FiniteCandidateGenerator, PairedScore, assess_advantage, candidate_error, KnownModelWorldModel

    def test_uncertainty_gate_requires_all_samples_to_beat_margin(self):
        _, _, Score, assess, _, _ = self.api()
        accepted = assess([Score(100, 90), Score(100, 95)], margin=4)
        self.assertTrue(accepted.accepted)
        self.assertEqual(accepted.minimum_gain, 5)
        self.assertFalse(assess([Score(100, 90), Score(100, 101)]).accepted)
        self.assertFalse(assess([Score(100, 100)]).accepted)
        self.assertFalse(assess([]).accepted)
        self.assertFalse(assess([Score(float('nan'), 0)]).accepted)
        with self.assertRaises(ValueError):
            assess([Score(1, 0)], margin=-1)

    def test_candidate_rejects_stale_future_and_ineligible_target(self):
        Candidate, _, _, _, error, _ = self.api()
        sim = Simulation(ScenarioConfig(seed=21))
        obs, _ = sim.peek()
        from dataclasses import replace
        obs = replace(obs, frame=10, alarms=('flock_splitting', 'stagnation'))
        stale = Candidate('stale', 'HARD_TO_GUIDE', 0, 30, 0, 'numeric')
        future = replace(stale, issued_frame=11)
        self.assertEqual(error(stale, obs, sim.settings, sim.controller.low), 'stale')
        self.assertEqual(error(future, obs, sim.settings, sim.controller.low), 'future_frame')
        invalid = replace(stale, issued_frame=10, target_sheep_id=200)
        self.assertEqual(error(invalid, obs, sim.settings, sim.controller.low), 'ineligible_target')
        self.assertEqual(error(replace(invalid, target_sheep_id=True), obs, sim.settings, sim.controller.low), 'ineligible_target')

    def test_rule_forecast_matches_cloned_runtime_without_mutating_it(self):
        Candidate, _, _, _, _, Model = self.api()
        sim = Simulation(ScenarioConfig(seed=70, num_abnormal_a=0, num_abnormal_b=0))
        for _ in range(100): sim.step()
        saved = sim.state_record()
        history = list(sim.detector.history_dist_to_goal)
        memory = vars(sim.controller.low).copy()
        prediction = Model().evaluate(sim, Candidate.follow_rule(sim.frame), horizon=100)
        actual = sim.clone().run()
        self.assertTrue(prediction['task_outcome']['success'])
        self.assertEqual(prediction['task_outcome']['frames'], actual['metrics']['frames'])
        self.assertEqual(prediction['access'], 'privileged_known_dynamics')
        self.assertEqual(sim.state_record(), saved)
        self.assertEqual(sim.detector.history_dist_to_goal, history)
        self.assertEqual(vars(sim.controller.low), memory)

    def test_counterfactual_clones_controller_and_alarm_memory(self):
        _, Provider, _, _, _, _ = self.api()
        sim = Simulation(ScenarioConfig(seed=21))
        for _ in range(170): sim.step()
        cloned = sim.clone()
        cloned.step()
        self.assertEqual(sim.frame, 170)
        self.assertEqual(cloned.frame, 171)
        obs, _ = sim.peek()
        memory = vars(sim.controller.low).copy()
        candidates = Provider().propose(obs, sim.controller.low)
        self.assertEqual(vars(sim.controller.low), memory)
        self.assertEqual(candidates[0].execution_policy, 'FOLLOW_RULE')
        self.assertLessEqual(len(candidates), 7)
        self.assertEqual(len({candidate.candidate_id for candidate in candidates}), len(candidates))

    def test_delay_audit_validates_options_even_without_candidates(self):
        from shepherding.intervention.delay_study import study_delays
        sim = Simulation(ScenarioConfig(seed=70, overrides={'DANGER_DISPERSION_THRESHOLD':1e6, 'DANGER_MEAN_SPREAD_THRESHOLD':1e6}))
        for values in ({'margin':float('nan')}, {'margin':-1}, {'max_age_frames':-1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                study_delays(sim, delays=[0], horizon=2, **values)

    def test_delay_study_records_exact_execution_frames_and_no_live_mutation(self):
        from shepherding.intervention.delay_study import study_delays
        sim = Simulation(ScenarioConfig(seed=21, max_steps=250))
        for _ in range(170): sim.step()
        initial = sim.state_record()
        study = study_delays(sim, delays=[0, 1, 3], horizon=50)
        self.assertEqual(study['trigger_frame'], 170)
        self.assertEqual(study['evaluation_end_frame'], 220)
        self.assertEqual([row['adoption_frame'] for row in study['delays']], [170, 171, 173])
        self.assertEqual(sim.state_record(), initial)
        self.assertEqual(study['future_interventions'], False)
        self.assertEqual(study['access'], 'privileged_known_dynamics')
        self.assertIn('robust_admission', study)
        with self.assertRaises(ValueError):
            study_delays(sim, delays=[0, 0], horizon=50)



class TriggerContextTests(unittest.TestCase):
    def test_delayed_commit_retains_original_alarm_context(self):
        from shepherding.controllers.candidates import FiniteCandidateGenerator
        from shepherding.world_model import KnownModelWorldModel
        sim=Simulation(ScenarioConfig(seed=70,overrides={
            'DANGER_STAGNATION_FRAMES':5,'DANGER_STAGNATION_THRESHOLD':1,
            'DANGER_DISPERSION_THRESHOLD':24,'DANGER_MEAN_SPREAD_THRESHOLD':12}))
        for _ in range(3): sim.step()
        obs,_=sim.peek()
        self.assertEqual(obs.alarms,('flock_splitting',))
        candidate=next(c for c in FiniteCandidateGenerator().propose(obs,sim.controller.low)
                       if c.mode=='COHESION_PRIORITY' and c.target_sheep_id==9)
        for _ in range(5): sim.step()
        self.assertEqual(sim.peek()[0].alarms,('flock_splitting','stagnation'))
        forecast=KnownModelWorldModel().evaluate(sim,candidate,horizon=20)['forecast']
        self.assertEqual(forecast['committed_frames'],14)
        self.assertEqual(forecast['release_reason'],'trigger_no_longer_relevant')

if __name__ == '__main__':
    unittest.main()
