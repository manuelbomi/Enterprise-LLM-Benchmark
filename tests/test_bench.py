"""
tests/test_bench.py — Unit tests for bench.py

These tests run on CPU with no network access.  They verify the two pure
functions (score, percentile) that all benchmark metrics depend on, and
smoke-test the data generation and rules pipeline end-to-end.

The CI workflow (see .github/workflows/ci.yml) runs these tests plus a full
`bench.py generate` and `bench.py run` execution on every push.

Run locally:
  python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest

# Make the project root importable regardless of how the tests are invoked.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import generate, percentile, read_jsonl, score


class TestScore(unittest.TestCase):
    """Unit tests for the score() function."""

    def test_correct_response(self):
        """A perfect JSON response with the right label is both valid and correct."""
        valid, correct = score('{"label":"PII"}', 'PII')
        self.assertTrue(valid)
        self.assertTrue(correct)

    def test_wrong_label(self):
        """A syntactically valid response with the wrong label is valid but not correct."""
        valid, correct = score('{"label":"PHI"}', 'PII')
        self.assertTrue(valid)
        self.assertFalse(correct)

    def test_unknown_label_value(self):
        """A label value that isn't in the allowed set is treated as schema-invalid."""
        valid, correct = score('{"label":"UNKNOWN_CATEGORY"}', 'PII')
        self.assertFalse(valid)
        self.assertFalse(correct)

    def test_extra_key_invalid(self):
        """Extra keys make the response schema-invalid (strict single-key contract)."""
        valid, correct = score('{"label":"PII","extra":1}', 'PII')
        self.assertFalse(valid)
        self.assertFalse(correct)

    def test_free_text_invalid(self):
        """Plain text (not JSON) must not be accepted."""
        valid, correct = score('The field is PII', 'PII')
        self.assertFalse(valid)
        self.assertFalse(correct)

    def test_array_response_invalid(self):
        """A JSON array is not a valid response."""
        valid, correct = score('["PII"]', 'PII')
        self.assertFalse(valid)
        self.assertFalse(correct)

    def test_empty_string_invalid(self):
        """An empty response is not valid."""
        valid, correct = score('', 'PII')
        self.assertFalse(valid)
        self.assertFalse(correct)

    def test_all_valid_labels(self):
        """Every known label is accepted by the schema validator."""
        for label in ('PII', 'CONFIDENTIAL', 'PUBLIC', 'PHI', 'SECRET', 'REVIEW'):
            with self.subTest(label=label):
                valid, _ = score(f'{{"label":"{label}"}}', label)
                self.assertTrue(valid)


class TestPercentile(unittest.TestCase):
    """Unit tests for the percentile() function."""

    def test_p95_four_elements(self):
        """p95 of [1,2,3,4] = 4 (ceiling method)."""
        self.assertEqual(percentile([1, 2, 3, 4], 0.95), 4)

    def test_p50_median(self):
        """p50 of [1,2,3,4,5] = 3."""
        self.assertEqual(percentile([1, 2, 3, 4, 5], 0.50), 3)

    def test_p100_max(self):
        """p100 always returns the maximum value."""
        self.assertEqual(percentile([10, 20, 30], 1.0), 30)

    def test_single_element(self):
        """A single-element list returns that element for any percentile."""
        self.assertEqual(percentile([42], 0.95), 42)

    def test_unsorted_input(self):
        """percentile must sort the input before indexing."""
        self.assertEqual(percentile([5, 1, 3, 2, 4], 0.80), 4)


class TestGenerateAndRun(unittest.TestCase):
    """
    Integration smoke test: generate a dataset, run the rules baseline,
    and verify the output structure.
    """

    def test_generate_creates_expected_files(self):
        """generate() must write three JSONL files with the right row counts."""
        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = os.getcwd()
            try:
                os.chdir(tmp)
                generate()
                for split, expected_count in [
                    ('train',      720),
                    ('validation',  60),
                    ('test',       120),
                ]:
                    rows = read_jsonl(f'data/{split}.jsonl')
                    self.assertEqual(
                        len(rows), expected_count,
                        msg=f'{split}.jsonl should have {expected_count} rows',
                    )
                    # Verify every row has the required fields.
                    for row in rows:
                        self.assertIn('id',     row)
                        self.assertIn('prompt', row)
                        self.assertIn('label',  row)
            finally:
                os.chdir(orig_dir)

    def test_rules_baseline_perfect_accuracy(self):
        """
        On the synthetic vocabulary the rules baseline must achieve 100 % accuracy.

        This test encodes the design contract: the benchmark vocabulary is
        deliberately chosen so that keyword matching is sufficient.  If this
        test fails, the generate() logic or the LABELS dict has changed
        inconsistently.
        """
        import argparse
        from bench import run

        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = os.getcwd()
            try:
                os.chdir(tmp)
                generate()

                args = argparse.Namespace(
                    name='rules',
                    mode='rules',
                    model='',
                    url='http://127.0.0.1:8000/v1',
                    key_env='OPENAI_API_KEY',
                    data='data/test.jsonl',
                    out='runs/rules',
                    concurrency=1,
                    repeat=1,
                    slo=5.0,
                    allow_remote=False,
                    gpu_hour=None,
                    input_price=None,
                    output_price=None,
                )
                run(args)

                with open(os.path.join('runs', 'rules', 'summary.json')) as fh:
                    summary = json.loads(fh.read())
                self.assertEqual(summary['accuracy'],       1.0)
                self.assertEqual(summary['schema_validity'], 1.0)
                self.assertEqual(summary['errors'],          0)
            finally:
                os.chdir(orig_dir)


if __name__ == '__main__':
    unittest.main()
