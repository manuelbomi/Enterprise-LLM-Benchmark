import unittest
from bench import score,percentile
class Tests(unittest.TestCase):
    def test_valid(self): self.assertEqual(score('{"label":"PII"}','PII'),(True,True))
    def test_wrong(self): self.assertEqual(score('{"label":"PHI"}','PII'),(True,False))
    def test_invalid(self):
        for s in ['bad','[]','{"label":"PII","extra":1}']: self.assertEqual(score(s,'PII'),(False,False))
    def test_percentile(self): self.assertEqual(percentile([1,2,3,4],.95),4)
