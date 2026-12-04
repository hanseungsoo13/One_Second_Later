import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / 'scripts/dicl/setup.sh'
REVISION = '6da6012ec0101ad02047ca7cba7b3eeb70d21d8c'


class DICLSetupTests(unittest.TestCase):
    def run_setup(self, *args, env=None):
        return subprocess.run(
            ['/bin/bash', str(SETUP), *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_plan_reports_pinned_checkout_and_default_environment(self):
        result = self.run_setup('--plan', env={'PATH': '/usr/bin:/bin'})

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(ROOT / 'external/DICL'), result.stdout)
        self.assertIn('dicl', result.stdout)
        self.assertIn(REVISION, result.stdout)

    def test_check_fails_before_side_effects_when_conda_is_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_setup('--check', env={'PATH': temp})

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('conda executable not found', result.stderr.lower())

    def test_check_rejects_a_missing_pinned_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            bin_dir = Path(temp) / 'bin'
            bin_dir.mkdir()
            conda = bin_dir / 'conda'
            conda.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
            conda.chmod(0o755)
            root = Path(temp) / 'missing-dicl'
            result = self.run_setup(
                '--check',
                env={
                    'PATH': f'{bin_dir}:/usr/bin:/bin',
                    'CONDA_EXE': str(conda),
                    'DICL_ROOT': str(root),
                },
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('dicl checkout missing', result.stderr.lower())
        self.assertFalse(root.exists())

    def test_plan_uses_explicit_checkout_and_environment_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'source'
            result = self.run_setup(
                '--plan',
                env={
                    'PATH': '/usr/bin:/bin',
                    'DICL_ROOT': str(root),
                    'CONDA_ENV_NAME': 'dicl-custom',
                },
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(root), result.stdout)
        self.assertIn('dicl-custom', result.stdout)

    def test_setup_reuses_an_already_pinned_clean_checkout_without_fetching(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            bin_dir = temp_path / 'bin'
            bin_dir.mkdir()
            root = temp_path / 'DICL'
            (root / '.git').mkdir(parents=True)
            git_log = temp_path / 'git.log'
            git = bin_dir / 'git'
            git.write_text(
                '#!/bin/sh\n'
                'printf "%s\\n" "$*" >> "$GIT_LOG"\n'
                'case "$*" in\n'
                '  *"status --porcelain"*) exit 0 ;;\n'
                f'  *"rev-parse HEAD"*) printf "%s\\n" "{REVISION}" ;;\n'
                '  *) exit 0 ;;\n'
                'esac\n',
                encoding='utf-8',
            )
            git.chmod(0o755)
            conda = bin_dir / 'conda'
            conda.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = env ] && [ "$2" = list ]; then printf "dicl /fake/env\\n"; fi\n'
                'exit 0\n',
                encoding='utf-8',
            )
            conda.chmod(0o755)

            result = self.run_setup(
                env={
                    'PATH': f'{bin_dir}:/usr/bin:/bin',
                    'CONDA_EXE': str(conda),
                    'DICL_ROOT': str(root),
                    'GIT_LOG': str(git_log),
                },
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            git_calls = git_log.read_text(encoding='utf-8')
            self.assertNotIn('fetch', git_calls)
            self.assertNotIn('checkout', git_calls)


if __name__ == '__main__':
    unittest.main()
