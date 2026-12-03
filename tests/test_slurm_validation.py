import json
import tempfile
import unittest
from pathlib import Path

from configuration.validate_run import validate


class SlurmValidationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.path = self.output / "runs/first/benchmark.json"
        self.path.parent.mkdir(parents=True)
        self.codes = ["MMM", "NNN"]
        self.report = {
            "command_args": {"libraries": self.codes, "repeats": 1},
            "results": [
                {"library": lib, "validated": True, "runs": [{"validated": True}]}
                for lib in self.codes
            ],
            "failures": [],
        }

    def check_report(self):
        self.path.write_text(json.dumps(self.report))
        validate(self.output, self.codes)

    def test_requested_subset(self):
        self.check_report()

    def test_duplicate_replaces_requested_library(self):
        self.report["results"][1]["library"] = "MMM"
        with self.assertRaises(ValueError):
            self.check_report()

    def test_incomplete_repetitions(self):
        self.report["command_args"]["repeats"] = 2
        with self.assertRaises(ValueError):
            self.check_report()

    def test_failed_repetition(self):
        self.report["results"][0]["runs"][0]["validated"] = False
        with self.assertRaises(ValueError):
            self.check_report()

    def test_runner_reported_failure(self):
        self.report["failures"].append({"library": "NNN"})
        with self.assertRaises(ValueError):
            self.check_report()

    def test_missing_or_ambiguous_report(self):
        with self.assertRaises(ValueError):
            validate(self.output, self.codes)
        second = self.output / "runs/second/benchmark.json"
        second.parent.mkdir()
        second.write_text("{}")
        with self.assertRaises(ValueError):
            self.check_report()
