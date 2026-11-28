import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest


class CLITests(unittest.TestCase):
    def command(self, *arguments):
        return subprocess.run([sys.executable, '-m', 'shepherding', *arguments],
                              capture_output=True, text=True, timeout=30)

    def test_installed_cli_works_without_checkout_on_sys_path(self):
        with tempfile.TemporaryDirectory() as folder:
            command = subprocess.run([sys.executable, '-I', '-m', 'shepherding',
                'run', '--seed', '70', '--max-steps', '2', '--output', str(Path(folder) / 'run')],
                cwd=folder, capture_output=True, text=True, timeout=30)
            self.assertEqual(command.returncode, 0, command.stderr)
            self.assertEqual(json.loads(command.stdout)['metrics']['frames'], 2)

    def test_real_cli_run_is_a_valid_exclusive_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'run'
            run = self.command('run', '--seed', '70', '--max-steps', '3', '--output', str(output))
            self.assertEqual(run.returncode, 0, run.stderr)
            from shepherding.evaluation.artifacts import validate_run
            record = validate_run(output)
            self.assertEqual(record['metrics']['frames'], 3)
            again = self.command('run', '--max-steps', '3', '--output', str(output))
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(validate_run(output), record)

    def test_cli_rejects_duplicate_seeds_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'batch'
            result = self.command('benchmark', '--seeds', '70,70', '--max-steps', '2', '--output', str(output))
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_two_rule_policies_can_be_compared_on_identical_scenes(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / name for name in ('rule', 'no_repair')]
            for output, controller in zip(roots, ['legacy_rule', 'rule_no_repair']):
                result = self.command('benchmark', '--seeds', '70,71', '--max-steps', '3',
                                      '--controller', controller, '--output', str(output))
                self.assertEqual(result.returncode, 0, result.stderr)
            result = self.command('compare', *(str(path) for path in roots))
            self.assertEqual(result.returncode, 0, result.stderr)
            comparison = json.loads(result.stdout)
            self.assertEqual(comparison['pairs'], 2)


if __name__ == '__main__': unittest.main()
