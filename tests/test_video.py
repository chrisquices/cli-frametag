"""Build FrameTag first, then run python3 tests/test_video.py."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from ffmpeg import prepare_ffmpeg


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                    '-filter_threads', '1', *args], check=True, timeout=90)


def damage_packets(source, indices):
    packets = json.loads(subprocess.check_output([
        'ffprobe', '-loglevel', 'error', '-select_streams', 'v:0', '-show_packets',
        '-show_entries', 'packet=pos,size', '-of', 'json', source], timeout=30))['packets']
    data = bytearray(source.read_bytes())
    for index in indices:
        packet = packets[index]
        start, size = int(packet['pos']), int(packet['size'])
        data[start:start+size] = bytes(size)
    path = source.with_name('damaged-' + source.name)
    path.write_bytes(data)
    return path


class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.scanner = cls.folder / 'scanner'
        headers, flags, _ = prepare_ffmpeg(ROOT / '.build')
        subprocess.run(['clang++', '-std=c++20', '-Wall', '-Wextra', '-O2',
                        '-Isrc', '-isystem', headers, 'src/video.cpp', 'src/sampling.cpp',
                        'tests/video.cpp', *flags, '-o', cls.scanner], cwd=ROOT, check=True)
        # A small frame size keeps a 24-minute timeline cheap to generate.
        cls.long = cls.folder / 'long.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=4:duration=1440',
               '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast',
               '-g', '24', '-sc_threshold', '0', '-bf', '2', cls.long)
        cls.short = cls.folder / 'short.avi'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=4:duration=2',
               '-c:v', 'mjpeg', '-threads', '1', cls.short)

    def scan(self, path):
        output = subprocess.check_output([self.scanner, path], text=True, timeout=45)
        stats, primary, secondary = output.splitlines()
        duration, decoded, seeks, probes, damaged, retried = map(float, stats.split())
        first, second = [list(map(float, line.split())) for line in (primary, secondary)]
        self.assertEqual(sorted(first), first)
        self.assertEqual(sorted(second), second)
        times = first + second
        self.assertTrue(all(0 <= t < duration for t in times))
        self.assertEqual(len(times), len(set(times)))
        if duration > 180:
            self.assertEqual((len(first), len(second)), (12, 36))
            self.assertLess(min(times), duration / 4)
            self.assertGreater(max(times), 3 * duration / 4)
        return duration, decoded, seeks, probes, damaged, retried

    def test_keyframe_seeking(self):
        mkv = self.folder / 'long.mkv'
        ffmpeg('-i', self.long, '-map', '0:v', '-c', 'copy', mkv)
        for path in (self.long, mkv):
            with self.subTest(file=path.name):
                duration, decoded, seeks, probes, damaged, retried = self.scan(path)
                self.assertAlmostEqual(duration, 1440, delta=0.25)
                self.assertGreater(seeks, 0)
                self.assertLess(decoded, 5760)
                self.assertEqual((probes, damaged, retried), (144, 0, 0))

    def test_longer_audio_uses_video_eof_without_rescanning(self):
        path = self.folder / 'long-audio.mkv'
        ffmpeg('-i', self.long, '-f', 'lavfi', '-i', 'anullsrc=r=8000:cl=mono:d=1800',
               '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'flac', path)
        duration, decoded, seeks, _, _, retried = self.scan(path)
        self.assertAlmostEqual(duration, 1440, delta=0.25)
        self.assertGreater(seeks, 0)
        self.assertLess(decoded, 5760)
        self.assertFalse(retried)

    def test_transport_stream_falls_back_after_overshoot(self):
        # Six-second keyframe intervals exceed the unindexed seek preroll.
        path = self.folder / 'long.ts'
        ffmpeg('-i', self.long, '-map', '0:v', '-c', 'copy', path)
        duration, decoded, seeks, _, _, retried = self.scan(path)
        self.assertAlmostEqual(duration, 1440, delta=0.25)
        self.assertEqual((decoded, seeks, retried), (5760, 0, 1))

    def test_damaged_frames(self):
        # Intra-only MJPEG lets us damage one frame without losing the others.
        path = damage_packets(self.short, [3])
        _, decoded, _, probes, damaged, _ = self.scan(path)
        self.assertEqual((decoded, probes, damaged), (7, 7, 1))
        path = damage_packets(self.short, range(8))
        bad = subprocess.run([self.scanner, path], text=True, capture_output=True, timeout=15)
        self.assertEqual(bad.returncode, 1)
        self.assertIn('No video frames could be decoded', bad.stderr)

    def test_damaged_h264_start_and_end(self):
        path = self.folder / 'reordered.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=10:duration=3',
               '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast', '-g', '10',
               '-bf', '2', '-x264-params', 'b-adapt=0:b-pyramid=none', '-sc_threshold', '0', path)
        # The first keyframe takes its dependent pictures with it. The last
        # packet is a B-frame, with a good frame still waiting to be drained.
        for index, expected in [(0, 20), (-1, 29)]:
            with self.subTest(packet=index):
                duration, decoded, _, _, damaged, _ = self.scan(damage_packets(path, [index]))
                self.assertEqual((duration, decoded, damaged), (3, expected, 1))

    def test_animations(self):
        for extension in ('gif', 'apng', 'webp'):
            with self.subTest(extension=extension):
                path = self.folder / ('animation.' + extension)
                if extension == 'webp':
                    ffmpeg('-i', self.short, self.folder / 'frame-%d.png')
                    frames = sorted(self.folder.glob('frame-*.png'))
                    subprocess.run(['img2webp', '-lossless', '-d', '250', *frames, '-o', path],
                                   check=True, capture_output=True, timeout=30)
                else:
                    ffmpeg('-i', self.short, path)
                self.assertEqual(self.scan(path), (2, 8, 0, 8, 0, 0))

    def test_standalone_binary(self):
        # Exercise concurrent ONNX setup when the runner has enough available RAM.
        result = subprocess.run([ROOT / 'dist/frametag', self.short, '--categories', 'rating',
                                 '--threshold', '0', '--parallel', '2'], check=True, text=True, capture_output=True,
                                env={**os.environ, 'FRAMETAG_DEVICE': 'cpu'}, timeout=300)
        self.assertIn('2 PixAI, 6 WD', result.stderr)
        self.assertRegex(result.stderr, r'Worker 2 |Falling back to 1 worker\.')
        ratings = json.loads(result.stdout)['tags']
        self.assertEqual(set(ratings), {'rating:g', 'rating:s', 'rating:q', 'rating:e'})
        self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in ratings.values()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
