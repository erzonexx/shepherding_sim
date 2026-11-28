import copy
import unittest


def record(seed, success, frames, controller='rule'):
    return {'manifest': {'task_version':'legacy-first-entry-v1', 'family_id':f'legacy-seed-{seed}',
        'seed':seed, 'controller':controller, 'scenario':{'seed':seed, 'max_steps':100},
        'clock':{'mode':'unpaced'}, 'split':'train', 'observation_access':'no_types'},
        'metrics':{'success':success, 'frames':frames, 'max_steps':100},
        'initial_state':{'positions':[[seed, 0]]},
        'truth':{'sheep_statuses':['A','Normal'], 'settings':{'DOG_MAX_SPEED':1.5}}}


class PairedEvaluationTests(unittest.TestCase):
    def test_pairing_is_by_scene_not_file_order(self):
        from shepherding.evaluation.comparison import compare_runs
        left = [record(1, True, 60), record(2, False, 100), record(3, True, 80)]
        right = [record(3, False, 100, 'new'), record(1, True, 50, 'new'), record(2, True, 70, 'new')]
        result = compare_runs(left, right)
        self.assertEqual(result['pairs'], 3)
        self.assertEqual(result['rescued'], 1)
        self.assertEqual(result['lost'], 1)
        self.assertEqual(result['mcnemar_exact_two_sided_p'], 1.0)
        self.assertAlmostEqual(result['mean_capped_frames_delta'], -20/3)
        self.assertEqual(result['success_rate_delta_percentage_points'], 0)

    def test_exact_p_for_all_discordant_improvements(self):
        from shepherding.evaluation.comparison import compare_runs
        result = compare_runs([record(i, False, 100) for i in range(6)],
                              [record(i, True, 80, 'new') for i in range(6)])
        self.assertEqual(result['mcnemar_exact_two_sided_p'], 0.03125)

    def test_rejects_mixed_controller_identity_within_an_arm(self):
        from shepherding.evaluation.comparison import compare_runs
        left = [record(1, True, 50), record(2, True, 60)]
        right = [record(1, True, 40, 'new'), record(2, True, 40, 'different')]
        with self.assertRaises(ValueError):
            compare_runs(left, right)

    def test_rejects_unpaired_duplicate_or_different_protocol(self):
        from shepherding.evaluation.comparison import compare_runs
        original = record(1, True, 50)
        other = copy.deepcopy(original)
        other['manifest']['scenario']['max_steps'] = 200
        for left, right in [([], []), ([original], []), ([original, original], [original]),
                            ([original], [other]), ([original], [record(2, True, 50)])]:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                compare_runs(left, right)
        other = copy.deepcopy(original)
        other['initial_state'] = {'positions':[[999, 0]]}
        with self.assertRaises(ValueError): compare_runs([original], [other])



class BenchmarkIntegrityTests(unittest.TestCase):
    def test_declared_benchmark_seeds_and_controller_are_binding(self):
        import json
        from pathlib import Path
        import tempfile
        from shepherding.cli import run_episode
        from shepherding.configuration import ScenarioConfig
        from shepherding.evaluation.comparison import load_runs
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            run_episode(ScenarioConfig(seed=70,max_steps=1),root/'seed-70')
            index={'schema_version':'asi-benchmark-v1','status':'complete','runs':['seed-70'],
                   'seeds':[70,71],'controller':'legacy_rule'}
            (root/'benchmark.json').write_text(json.dumps(index))
            with self.assertRaises(ValueError): load_runs(root)
            index['seeds']=[70]
            index['controller']='different'
            (root/'benchmark.json').write_text(json.dumps(index))
            with self.assertRaises(ValueError): load_runs(root)

    def test_truth_differences_cannot_be_pooled_as_paired_scenes(self):
        from shepherding.evaluation.comparison import compare_runs
        original=record(1,True,50)
        for truth in ({'sheep_statuses':['Normal','A'],'settings':{'DOG_MAX_SPEED':1.5}},
                      {'sheep_statuses':['A','Normal'],'settings':{'DOG_MAX_SPEED':2.0}}):
            changed=copy.deepcopy(original)
            changed['truth']=truth
            with self.assertRaises(ValueError): compare_runs([original],[changed])

if __name__ == '__main__':
    unittest.main()
