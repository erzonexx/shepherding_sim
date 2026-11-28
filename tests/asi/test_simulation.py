"""Migration checks against the independent, frozen legacy execution path."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import config as legacy_config
from detector import Detector
from environment import SwarmEnv
from low_level_controller import LowLevelController
from run_experiments import temporary_config


class SimulationTests(unittest.TestCase):
    def api(self):
        import shepherding.configuration as configuration
        from shepherding.simulation import Simulation
        return configuration.ScenarioConfig, Simulation

    def test_importable_runtime(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec('shepherding.configuration'))

    def test_each_frame_matches_original_mixed_rule(self):
        ScenarioConfig, Simulation = self.api()
        for seed, counts in [(70, (0, 0, 0)), (21, (5, 5, 5)), (10, (0, 0, 4))]:
            scenario = ScenarioConfig(seed=seed, max_steps=500,
                num_abnormal_a=counts[0], num_abnormal_b=counts[1], num_abnormal_c=counts[2])
            migrated = Simulation(scenario)
            with temporary_config(USE_FIXED_SEED=True, RANDOM_SEED=seed, MAX_STEPS=500,
                NUM_ABNORMAL_A=counts[0], NUM_ABNORMAL_B=counts[1], NUM_ABNORMAL_C=counts[2]):
                original = SwarmEnv()
                detector = Detector(legacy_config.DANGER_DISPERSION_THRESHOLD,
                    legacy_config.DANGER_MEAN_SPREAD_THRESHOLD, legacy_config.DANGER_STAGNATION_FRAMES,
                    legacy_config.DANGER_STAGNATION_THRESHOLD)
                for _ in range(500):
                    alarms, metrics, _ = detector.detect(original.sheep_pos, original.goal_pos)
                    original.record_frame_metrics(metrics)
                    expected_success = original.step(alarms)
                    transition = migrated.step()
                    self.assertEqual(expected_success, transition.success)
                    self.assertEqual(original.current_frame, migrated.frame)
                    np.testing.assert_array_equal(original.sheep_pos, migrated.state.sheep_positions)
                    np.testing.assert_array_equal(original.sheep_vel, migrated.state.sheep_velocities)
                    np.testing.assert_array_equal(original.dog_pos, migrated.state.dog_position)
                    self.assertEqual(original.current_mode, migrated.state.current_mode)
                    self.assertEqual(detector.history_dist_to_goal, migrated.detector.history_dist_to_goal)
                    if transition.action is not None:
                        self.assertEqual(original.target_sheep_id, transition.action.target_sheep_id)
                    if expected_success:
                        break

    def test_last_motion_entry_keeps_legacy_timeout_semantics(self):
        ScenarioConfig, Simulation = self.api()
        scenario = ScenarioConfig(seed=70, max_steps=144,
            num_abnormal_a=0, num_abnormal_b=0, num_abnormal_c=0)
        short = Simulation(scenario).run()
        long = Simulation(replace(scenario, max_steps=145)).run()
        self.assertFalse(short['metrics']['success'])
        self.assertEqual(short['metrics']['final_inside_goal'], 20)
        self.assertEqual(short['metrics']['motion_steps'], 144)
        self.assertTrue(long['metrics']['success'])
        self.assertEqual(long['metrics']['frames'], 145)
        self.assertEqual(long['metrics']['motion_steps'], 144)
        self.assertEqual(len(long['states']), 146)
        self.assertEqual(len(long['actions']), 144)

    def test_rng_and_interleaved_simulations_are_isolated(self):
        ScenarioConfig, Simulation = self.api()
        np.random.seed(431)
        rng_before = np.random.get_state()
        first = Simulation(ScenarioConfig(seed=70, max_steps=20))
        second = Simulation(ScenarioConfig(seed=81, max_steps=20, goal_retention_enabled=False))
        for _ in range(20):
            first.step()
            second.step()
        reference = Simulation(ScenarioConfig(seed=70, max_steps=20))
        reference.run()
        np.testing.assert_array_equal(first.state.sheep_positions, reference.state.sheep_positions)
        after = np.random.get_state()
        self.assertEqual(rng_before[0], after[0])
        np.testing.assert_array_equal(rng_before[1], after[1])
        self.assertEqual(rng_before[2:], after[2:])
        self.assertTrue(legacy_config.GOAL_RETENTION_ENABLED)

    def test_observations_do_not_expose_truth_or_mutate_simulation(self):
        ScenarioConfig, Simulation = self.api()
        sim = Simulation(ScenarioConfig(seed=70))
        transition = sim.step()
        obs = transition.observation
        self.assertFalse(hasattr(obs, 'sheep_statuses'))
        self.assertFalse(obs.sheep_positions.flags.writeable)
        saved = sim.state.sheep_positions.copy()
        obs.sheep_positions.setflags(write=True)
        obs.sheep_positions[:] = 0
        np.testing.assert_array_equal(saved, sim.state.sheep_positions)
        count = len(sim.detector.history_dist_to_goal)
        sim.state_record()
        sim.state_record()
        self.assertEqual(count, len(sim.detector.history_dist_to_goal))

    def test_done_runtime_refuses_further_steps(self):
        ScenarioConfig, Simulation = self.api()
        sim = Simulation(ScenarioConfig(max_steps=1))
        sim.step()
        with self.assertRaises(RuntimeError):
            sim.step()
        self.assertEqual(sim.run()["metrics"]["frames"], 1)

    def test_configuration_rejects_invalid_counts_and_unsafe_overrides(self):
        ScenarioConfig, _ = self.api()
        for values in ({'num_abnormal_a':-1}, {'max_steps':0}, {'seed':True},
                       {'num_sheep':2}, {'nominal_hz':float('nan')},
                       {'overrides':{'DATA_LOG_DIR':'/tmp'}},
                       {'overrides':{'WEIGHT_COHESION':float('inf')}}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ScenarioConfig(**values)



class ControllerFailureTests(unittest.TestCase):
    def test_controller_failure_prevents_exporting_a_complete_episode(self):
        from shepherding.configuration import ScenarioConfig
        from shepherding.simulation import Simulation
        class Broken:
            def decide(self, observation):
                raise ValueError('broken proposal')
        sim=Simulation(ScenarioConfig(max_steps=2),Broken())
        with self.assertRaises(ValueError): sim.step()
        with self.assertRaises(RuntimeError): sim.step()
        with self.assertRaises(RuntimeError): sim.run()

if __name__ == '__main__':
    unittest.main()
