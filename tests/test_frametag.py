"""Run from the project root with python3 tests/test_frametag.py."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FrameTagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.cli = Path(temp.name) / 'frametag'
        cls.sampler = Path(temp.name) / 'sampler'
        cls.video = Path(temp.name) / 'clip.mp4'
        cls.video.touch()
        cxx = ['clang++', '-std=c++20', '-Wall', '-Wextra', '-Isrc']
        subprocess.run([*cxx, 'src/main.cpp', 'tests/predictions.cpp', '-o', cls.cli],
                       cwd=ROOT, check=True)
        subprocess.run([*cxx, 'src/sampling.cpp', 'tests/sampling.cpp', '-o', cls.sampler],
                       cwd=ROOT, check=True)

    def invoke(self, *args, status=0):
        result = subprocess.run([self.cli, self.video, *args], text=True, capture_output=True,
                                env={**os.environ, 'FRAMETAG_DEVICE': 'cpu'})
        self.assertEqual(result.returncode, status, result.stderr)
        if status:
            self.assertEqual(result.stdout, '')
            self.assertIn('categor', result.stderr.lower())
            return
        return json.loads(result.stdout)['tags']

    def test_tag_consolidation(self):
        tags = self.invoke()
        self.assertEqual(tags['sky'], 0.9375)    # WD wins on the second frame.
        self.assertEqual(tags['water'], 0.875)   # PixAI wins on the first.
        self.assertEqual(tags['series'], 0.5)
        self.assertAlmostEqual(tags['pool'], 0.8)
        self.assertNotIn('below_threshold', tags)
        self.assertEqual(list(tags.values()), sorted(tags.values(), reverse=True))
        strict = self.invoke('--threshold', '95')
        self.assertEqual(set(strict), {'sky', 'water', 'pool'})
        self.assertEqual(strict['water'], 0.8125)

    def test_category_filtering(self):
        groups = self.invoke('--grouped')
        self.assertEqual(list(groups), ['general', 'character', 'copyright', 'style', 'meta', 'rating'])
        self.assertEqual({k: v for group in groups.values() for k, v in group.items()}, self.invoke())
        args = ['--categories', 'rating,meta,character']
        selected = self.invoke(*args, '--grouped')
        self.assertEqual(list(selected), ['character', 'meta', 'rating'])
        self.assertEqual(selected, {'character': {'hero': 0.625}, 'meta': {},
                                    'rating': {'rating:g': 0.75}})
        self.assertEqual(self.invoke(*args), {'hero': 0.625, 'rating:g': 0.75})
        self.assertEqual(self.invoke('--categories', 'style'), {'artist': 0.5625})
        for invalid in ('', 'general,', 'general,unknown'):
            with self.subTest(invalid=invalid):
                self.invoke('--categories', invalid, status=2)

    def test_frame_sampling(self):
        subprocess.run([self.sampler, 'sampling'], check=True)

    def test_deduplication(self):
        subprocess.run([self.sampler, 'deduplication'], check=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
