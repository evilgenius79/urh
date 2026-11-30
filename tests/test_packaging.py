import os
import re
import subprocess
import sys
import unittest

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

PROJECT_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))


@unittest.skipUnless(
    os.path.isfile(os.path.join(PROJECT_DIR, "setup.py")), "needs a source checkout"
)
class TestPackaging(unittest.TestCase):
    """
    When there is no prebuilt wheel for a platform, pip and pipx build URH from source
    in an isolated environment, which only contains the declared build requirements.

    See https://github.com/jopohl/urh/issues/1203
    """

    @staticmethod
    def read_build_system() -> dict:
        with open(os.path.join(PROJECT_DIR, "pyproject.toml"), "rb") as f:
            return tomllib.load(f)["build-system"]

    def test_build_requirements_are_declared(self):
        build_system = self.read_build_system()
        self.assertEqual(build_system["build-backend"], "setuptools.build_meta")

        requirements = {
            re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0].lower()
            for requirement in build_system["requires"]
        }
        # setup.py imports all of them
        for name in ("setuptools", "cython", "numpy"):
            self.assertIn(name, requirements)

    def test_setup_py_reports_missing_numpy(self):
        # Run setup.py through the build backend like pip does, that is, without having
        # the project directory on sys.path. Furthermore, pretend numpy is not installed.
        code = (
            "import importlib, os, sys\n"
            "sys.path[:] = [p for p in sys.path if p not in ('', os.getcwd())]\n"
            "sys.modules['numpy'] = None\n"
            "backend = importlib.import_module(sys.argv[1])\n"
            "backend.get_requires_for_build_wheel()\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, self.read_build_system()["build-backend"]],
            cwd=PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        output = result.stdout + result.stderr

        self.assertNotEqual(result.returncode, 0, msg=output)
        self.assertNotIn("No module named 'src'", output)
        self.assertIn("You need numpy to build URH's extensions", result.stderr)
        # Without numpy, Cython can not resolve "cimport numpy" and crashes
        self.assertNotIn("Cythonizing", output)
