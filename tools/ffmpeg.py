"""Build stock FFmpeg libraries and the dav1d software AV1 decoder for static linking."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from fetch_fp16 import download

FFMPEG = 'ffmpeg-9.1'
DAV1D = 'dav1d-1.5.3'


def prepare_ffmpeg(build):
    prefix = build / f'{FFMPEG}-{DAV1D}'
    notices = prefix / 'notices'
    env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET='14.0', PKG_CONFIG_PATH='',
               PKG_CONFIG_LIBDIR=str(prefix / 'lib/pkgconfig'),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    if not notices.is_file():
        ff = build / (FFMPEG + '.tar.xz')
        av1 = build / (DAV1D + '.tar.xz')
        download('https://ffmpeg.org/releases/' + ff.name, ff,
                 '1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433')
        download('https://download.videolan.org/pub/videolan/dav1d/1.5.3/' + av1.name, av1,
                 '732010aa5ef461fa93355ed2c6c5fedb48ddc4b74e697eaabe8907eaeb943011')
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            work = Path(tmp)

            def run(*args, cwd=work):
                subprocess.run(args, env=env, cwd=cwd, check=True)

            run('tar', '-xf', av1)
            run('tar', '-xf', ff)
            # Stamp the release tarball's version directly, without repository discovery.
            version = work / DAV1D / 'include/meson.build'
            source = version.read_text()
            version.write_text(source[:source.index('dav1d_git_dir =')] +
                "rev_target = configure_file(input: 'vcs_version.h.in', output: 'vcs_version.h', "
                "configuration: {'VCS_TAG': meson.project_version()})\nsubdir('dav1d')\n")
            run('meson', 'setup', 'decoder', DAV1D, '--prefix', prefix, '--libdir=lib',
                '--default-library=static', '-Denable_tools=false', '-Denable_tests=false')
            run('meson', 'install', '-C', 'decoder')
            run('./configure', '--prefix=' + str(prefix), '--enable-static', '--disable-shared',
                '--disable-programs', '--disable-version-tracking', '--enable-libdav1d', cwd=work / FFMPEG)
            run('make', '-j' + str(os.cpu_count() or 4), 'install-libs', 'install-headers',
                cwd=work / FFMPEG)
            notices.write_bytes(
                b'FFmpeg 9.1 (https://ffmpeg.org/)\n' +
                (work / FFMPEG / 'LICENSE.md').read_bytes() +
                (work / FFMPEG / 'COPYING.LGPLv2.1').read_bytes() +
                b'\nThis software is based in part on the work of the Independent JPEG Group.\n' +
                (work / DAV1D / 'COPYING').read_bytes())
    flags = subprocess.check_output(
        ['pkg-config', '--static', '--libs', 'libavformat', 'libavcodec', 'libswscale', 'libavutil'],
        env=env, text=True)
    # Several codecs require the same system libraries. Keep each -l option
    # once without losing the repeated -framework argument pairs.
    libs = shlex.split(flags)
    return prefix / 'include', [arg for i, arg in enumerate(libs)
                                if not arg.startswith('-l') or arg not in libs[:i]], notices
