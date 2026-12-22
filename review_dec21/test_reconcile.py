from reconcile import classify,Decimal
import unittest
class Vintage(unittest.TestCase):
    def test_priority(self):
        self.assertEqual(classify(1,[1,1]),"as_of")
        self.assertEqual(classify(1,[Decimal('1.01'),1]),"later_exact")
    def test_boundary(self):
        self.assertEqual(classify(1,[Decimal('1.05')]),"near_as_of")
        self.assertEqual(classify(1,[Decimal('1.06')]),"unresolved")
