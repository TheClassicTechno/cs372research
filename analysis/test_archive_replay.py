import os
from pathlib import Path
import tempfile
import unittest
import json
from archive_replay import audit, score, PILLARS


class TestArchive(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(score({'pillar_scores':dict(zip(sorted(PILLARS), [.1,.2,.3,.4]))}),.25)

    def test_require_valid_scores(self):
        for bad in (False, -1, 1.01, float('nan'), '0'):
            with self.assertRaises(ValueError):
                score({'pillar_scores':dict.fromkeys(PILLARS,bad)})
        with self.assertRaises(ValueError):
            score({'pillar_scores':{}})

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'record').write_text('edited')
            for name in ('record','../outside'):
                (root/'PACKAGE_MANIFEST.json').write_text(json.dumps({'files':[{'path':name,'sha256':'bad'}]}))
                with self.assertRaises(ValueError):
                    audit(root)

    @unittest.skipUnless(os.getenv('DEBATE_ARCHIVE'), 'Full replay needs a local archive')
    def test_reproduction(self):
        result=audit(Path(os.environ['DEBATE_ARCHIVE']))
        self.assertEqual(result['agent_scores'],490)
        self.assertEqual(result['all_roles_enriched_runs'],210)
        self.assertAlmostEqual(result['sharpe_r'],.073547282352)
        self.assertAlmostEqual(result['return_r'],.026463989325)
