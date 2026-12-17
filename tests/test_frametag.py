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
        self.assertEqual(tags['sky'], 0.9375)    # WD wins over both PixAI frames.
        self.assertEqual(tags['water'], 0.875)   # PixAI wins on the first.
        self.assertEqual(tags['series'], 0.5)
        self.assertEqual(tags['pool'], 0.8)
        self.assertNotIn('below_threshold', tags)
        self.assertEqual(list(tags.values()), sorted(tags.values(), reverse=True))
        self.assertEqual(self.invoke('--threshold', '90'), {'sky': 0.9375})
        self.assertEqual(self.invoke('--threshold', '95'), {})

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

    def run_files(self, *args, status=0, overlap=False, memory_mib=None):
        env = {**os.environ, 'FRAMETAG_DEVICE': 'cpu'}
        if memory_mib is not None:
            env['FRAMETAG_TEST_AVAILABLE_MIB'] = str(memory_mib)
        if overlap:
            env['FRAMETAG_TEST_OVERLAP'] = '1'
        result = subprocess.run([self.cli, *args], text=True, capture_output=True, env=env, timeout=15)
        self.assertEqual(result.returncode, status, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()], result.stderr

    def test_parallel_options(self):
        for flags in [(), ('',), ('0',), ('-1',), ('6',), ('auto',), ('2.0',), ('--grouped',),
                      ('1', '--parallel', '2')]:
            with self.subTest(flags=flags):
                rows, error = self.run_files(self.video, '--parallel', *flags, status=2)
                self.assertEqual(rows, [])
                self.assertIn('--parallel', error)
        default, log = self.run_files(self.video)
        self.assertNotIn('Worker ', log)
        for count in range(1, 6):
            with self.subTest(count=count):
                self.assertEqual(self.run_files('--parallel', str(count), self.video)[0], default)

    def test_parallel_memory_limit(self):
        paths = [self.video.with_name(f'image-{i}.jpg') for i in range(6)]
        for path in paths:
            path.touch()
        expected, _ = self.run_files(*paths)
        for memory, count in [(0, 1), (2048, 1), (3072, 1), (5631, 1), (5632, 2), (8192, 3),
                              (10752, 4), (13312, 5), ('unknown', 1)]:
            with self.subTest(memory=memory):
                rows, log = self.run_files('--parallel', '5', *paths, memory_mib=memory)
                self.assertEqual(rows, expected)
                if count < 5:
                    self.assertIn(f'Falling back to {count} worker', log.splitlines()[0])
                else:
                    self.assertNotIn('Falling back', log)
                if count == 1:
                    self.assertNotIn('Worker ', log)
                else:
                    self.assertIn(f'Worker {count} ', log)
                    self.assertNotIn(f'Worker {count+1} ', log)
        _, log = self.run_files('--parallel', '2', *paths, memory_mib=16384)
        self.assertNotIn('Worker 3 ', log)

    def test_parallel_sessions_overlap_and_preserve_order(self):
        with tempfile.TemporaryDirectory() as folder:
            sky, water, video = (Path(folder) / f for f in ('sky.jpg', 'water.png', 'paired.mp4'))
            for path in (sky, water, video):
                path.touch()
            args = (sky, water, water, sky, video, sky, water, '--grouped', '--categories', 'general')
            expected, _ = self.run_files(*args)
            rows, log = self.run_files(*args, '--parallel', '2', overlap=True)
            self.assertEqual(rows, expected)
            self.assertEqual(rows[4]['tags']['general']['pool'], 0.96875)
            self.assertEqual(log.count('Scanning '), 1)

    def test_parallel_errors_are_isolated(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f for f in ('sky.jpg', 'bad-inference.jpg', 'water.jpg',
                                                'corrupt.jpg', 'sky.jpg', 'bad-frame.mp4', 'bad-wd.mp4', 'water.png')]
            for path in paths:
                path.touch()
            expected, _ = self.run_files(*paths, status=1)
            for count in ('2', '5'):
                rows, _ = self.run_files('--parallel', count, *paths, status=1)
                self.assertEqual(rows, expected)
                self.assertIn('0.250000s', rows[5]['error'])
                self.assertIn('1.250000s', rows[6]['error'])
                self.assertEqual(rows[-1]['tags'], {'water': 1})

    def test_multiple_files_preserve_order_and_separate_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ('sky.jpg', 'water.png', 'sky.jpg')]
            for path in paths:
                path.touch()
            expected = [{'file': str(p), 'tags': {p.stem: 1}} for p in paths]
            rows, _ = self.run_files(*paths)
            self.assertEqual(rows, expected)

    def test_single_worker_reads_ahead(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ('wait.png', 'signal.png')]
            for path in paths:
                path.touch()
            rows, _ = self.run_files(*paths)
            self.assertEqual([r['tags'] for r in rows], [{'sky': 1}, {'water': 1}])

    def test_folder_natural_order_and_appledouble_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = ['IMG_0.jpg', 'IMG_2.jpg', 'IMG_02.jpg', 'IMG_9.jpg', 'IMG_10.jpg',
                     'IMG_123456789123456789123456789.jpg', 'IMG_9999999999999999999999999999.jpg']
            for name in reversed(names + ['._IMG_2.jpg', '._movie.mp4']):
                (root / name).touch()
            rows, _ = self.run_files(root, '--parallel', '2')
            self.assertEqual([Path(row['file']).name for row in rows], names)
            ordered, _ = self.run_files(root / names[-1], root / names[0])
            self.assertEqual([Path(row['file']).name for row in ordered], [names[-1], names[0]])

    def test_directory_and_recursive_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / 'b'
            nested.mkdir()
            (nested / 'cycle').symlink_to(root, target_is_directory=True)
            for name in ('z.PNG', 'b/sky.jpg', 'a.png', 'notes.txt'):
                (root / name).touch()
            rows, _ = self.run_files(root)
            self.assertEqual([r['file'] for r in rows], [str(root / f) for f in ('a.png', 'z.PNG')])
            rows, _ = self.run_files(self.video, root, '--recursive', '--grouped', '--categories', 'general')
            self.assertEqual([r['file'] for r in rows],
                             [str(self.video), *(str(root / f) for f in ('a.png', 'b/sky.jpg', 'z.PNG'))])
            self.assertEqual(rows[2]['tags'], {'general': {'sky': 1}})
            single, _ = self.run_files(nested)
            self.assertEqual(single, [{'file': str(nested / 'sky.jpg'), 'tags': {'sky': 1}}])

    def test_partial_failures_and_escaping(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f for f in ('sky.jpg', 'bad-inference.jpg', 'water.jpg',
                                                'corrupt.jpg', 'a"b\\c\nd.png', 'missing.jpg')]
            for path in paths[:-1]:
                path.touch()
            rows, _ = self.run_files(*paths, status=1)
            self.assertEqual([row['file'] for row in rows], list(map(str, paths)))
            self.assertEqual(rows[0]['tags'], {'sky': 1})
            self.assertIn('Invalid image tensor', rows[1]['error'])
            self.assertEqual(rows[2]['tags'], {'water': 1})
            self.assertIn('Incomplete image data', rows[3]['error'])
            self.assertEqual(rows[4]['tags'], {'water': 1})
            self.assertEqual(rows[5]['error'], 'No such file or directory')
            self.assertEqual(self.run_files(paths[3], status=1)[0], [])
            self.assertEqual(self.run_files(paths[0])[0], [{'tags': {'sky': 1}}])

    def test_frame_sampling(self):
        subprocess.run([self.sampler, 'sampling'], check=True)

    def test_deduplication(self):
        subprocess.run([self.sampler, 'deduplication'], check=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
