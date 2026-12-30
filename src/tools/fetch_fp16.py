"""Fetch the two public FP16 models at pinned revisions."""
from pathlib import Path
import hashlib
import os
import subprocess
import tempfile

from vocabulary import MODELS, NAMES

FILES = [
    (NAMES['wd'], 'sugarknight/wd-eva02-large-tagger-v3-fp16',
     '55bd506f70801bfea01e49b98162ba0009e2a6f4', 'wd-eva02-large-tagger-v3-fp16.onnx',
     'd3b518d52e85181f46a8f5dec7da5f7268cefe1342d70dfcf4aefbe236dc7cb9'),
    (NAMES['pixai'], 'A1yCE/pixai-tagger-v1.0-onnx-fp16',
     '10a70bc4fc002fdc5b9378be1068faa71cf61203', 'model.onnx',
     'c5157c2037e71022a04e4a217af77400183dac34b7da1587727f3e089c087123'),
]


def check(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA256 for {path}. Expected {expected}, got {digest.hexdigest()}')


def download(url, path, digest):
    if path.exists():
        check(path, digest)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        subprocess.run(['curl', '--proto', '=https', '--retry', '3', '-fsSL', url, '-o', tmp], check=True)
        check(tmp, digest)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    for name, repo, revision, filename, digest in FILES:
        path = MODELS / name / 'fp16' / 'model.onnx'
        download(f'https://huggingface.co/{repo}/resolve/{revision}/{filename}', path, digest)
        print(f'{name} FP16 verified', flush=True)
