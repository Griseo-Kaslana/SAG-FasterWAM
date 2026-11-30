"""The model server must not import simulators; rollout workers must not load WAM code."""

import subprocess
import sys
import textwrap
import unittest


class EnvironmentIsolationTests(unittest.TestCase):
    def run_fresh(self, source):
        result = subprocess.run([sys.executable, "-c", textwrap.dedent(source)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_libero_server_does_not_import_simulator_or_training(self):
        self.run_fresh('''
            import sys
            from scripts.setup.check_environment import BlockImports
            sys.meta_path.insert(0, BlockImports([
                "libero", "mujoco", "robosuite", "sapien", "mplib",
                "datasets", "deepspeed", "fasterwam.trainer",
            ]))
            import experiments.libero.libero_model_server
            import experiments.robotwin.robotwin_model_server
        ''')

    def test_robotwin_identity_does_not_load_model_or_simulator_code(self):
        self.run_fresh('''
            import sys
            from scripts.setup.check_environment import BlockImports
            sys.meta_path.insert(0, BlockImports([
                "torch", "fasterwam.models", "fasterwam.datasets", "fasterwam.runtime",
                "transformers", "sapien", "mplib", "libero",
            ]))
            from experiments.robotwin.evaluation_identity import policy_identity
            identity = policy_identity({"action_infer_mode": "sag_coupling"})
            assert identity["resolved"]["options"]["sag_coupling_lambda"] == 0.1
        ''')

    def test_libero_client_does_not_import_model_code(self):
        self.run_fresh('''
            import sys
            from types import ModuleType
            from scripts.setup.check_environment import BlockImports
            # Only the external simulator API is stubbed; all rollout imports
            # (including shared FasterWAM utilities) are real.
            package = ModuleType("libero")
            package.__path__ = []
            backend = ModuleType("libero.libero")
            backend.__path__ = []
            backend.benchmark = object()
            backend.get_libero_path = lambda name: "/unused"
            envs = ModuleType("libero.libero.envs")
            envs.OffScreenRenderEnv = object
            envs.SubprocVectorEnv = object
            sys.modules.update({"libero": package, "libero.libero": backend,
                                "libero.libero.envs": envs})
            sys.meta_path.insert(0, BlockImports([
                "fasterwam.models", "fasterwam.datasets", "fasterwam.runtime", "fasterwam.trainer",
                "transformers", "datasets", "deepspeed", "accelerate", "modelscope",
            ]))
            import experiments.libero.eval_libero_single
            import experiments.libero.run_libero_manager
            import experiments.libero.eval_libero_plus_single
            import experiments.libero.run_libero_plus_manager
        ''')
