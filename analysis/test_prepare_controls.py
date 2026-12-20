import unittest
from prepare_controls import ARMS,conditions,respects_limit


class Controls(unittest.TestCase):
    def test_cross(self):
        rows=[conditions(a,.1,.079) for a in ARMS]
        self.assertEqual([x['apply_limit'] for x in rows],[False,True,False,True])
        self.assertEqual([x['nudge'] for x in rows],[False,False,True,True])
        self.assertTrue(all(x['extra_revisions']==1 for x in rows))

    def test_boundary(self):
        for p,r in ((.1,.08),(.099,0),(0,0)):
            self.assertFalse(conditions('both',p,r)['nudge'])
            self.assertTrue(conditions('both',p,r)['apply_limit'])

    def test_limits(self):
        self.assertTrue(respects_limit({'x':1},{'x':.95,'y':.05}))
        self.assertFalse(respects_limit({'x':1},{'x':.949,'y':.051}))
        self.assertFalse(respects_limit({'x':1},{'x':.95,'y':.02,'z':.03}))
        with self.assertRaises(ValueError):
            respects_limit({'x':1},{'x':.9})
