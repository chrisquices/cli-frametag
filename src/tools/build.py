"""Build the standalone PixAI + WD image and video tagger."""
import json
import nlohmann_json
from generate_contract import generate
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from fetch_fp16 import check, download
from ffmpeg import prepare_ffmpeg
from package_macos import package
from vocabulary import ROOT, MODELS, NAMES, vocabulary

BUILD = Path.home()/'Library/Caches/cli-frametag'
ORT = BUILD/'onnxruntime'
FLAGS = ['-arch','arm64','-mmacosx-version-min=14','-std=c++20','-O3','-Wall','-Wextra']
FRAMEWORKS = ['Foundation','ImageIO','CoreGraphics','Accelerate','CoreML','CoreFoundation','CoreVideo','Metal','MetalPerformanceShaders']


def prepare_runtime():
    library = ORT/'lib/libonnxruntime.a'
    if not library.is_file():
        archive = BUILD/'runtime.tgz'
        download('https://cdn.pyke.io/0/pyke:ort-rs/ms@1.22.0/aarch64-apple-darwin.tgz', archive,
                 '00fbfd6f08bac2a4e28c66723af900d58d1b4b1c73efba6290637cd3019883d5')
        subprocess.run(['tar','-xzf',archive,'-C',BUILD,'onnxruntime/lib/libonnxruntime.a'],check=True)
    if not (ORT/'include/onnxruntime_cxx_api.h').is_file() or not (ORT/'notices').is_file():
        package = BUILD/'ort.zip'
        download('https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg',
                 package,'d571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a')
        (ORT/'include').mkdir(exist_ok=True)
        with ZipFile(package) as z:
            (ORT/'notices').write_bytes(z.read('LICENSE')+b'\n'+z.read('ThirdPartyNotices.txt'))
            for f in z.namelist():
                if f.startswith('build/native/include/') and f.endswith('.h'):
                    (ORT/'include'/Path(f).name).write_bytes(z.read(f))
    return library


def compile_host(directory, library, headers, ffmpeg_flags):
    generate(directory)
    objects = []
    for name in ['main.mm', 'mcp.cpp', 'inference.cpp', 'macos.mm', 'projections.mm', 'video.cpp', 'sampling.cpp']:
        src = ROOT/'src'/name if name == 'main.mm' else ROOT/'src/core'/name
        obj = directory/(src.stem+'.o')
        opts = ['-fobjc-arc'] if src.suffix=='.mm' else []
        subprocess.run(['clang++', *FLAGS, *opts, '-isystem', ORT/'include',
                        '-I', directory, '-isystem', nlohmann_json.get_include(), '-I', ROOT/'src/core', '-isystem', headers, '-c', src, '-o', obj], check=True)
        objects.append(obj)
    flags = ['-Wl,-dead_strip,-headerpad,0x4000,-no_adhoc_codesign']
    for framework in FRAMEWORKS:
        flags.extend(['-framework', framework])
    host = directory/'host'
    subprocess.run(['clang++', *FLAGS, *objects, library, *ffmpeg_flags, *flags, '-o', host], check=True)
    for line in subprocess.check_output(['otool', '-L', host], text=True).splitlines()[1:]:
        if not line.strip().startswith(('/usr/lib/', '/System/Library/')):
            raise RuntimeError(f'Unexpected external library: {line.strip()}')
    return host


def assets(name, directory, checksums):
    from projections import prepare
    folder = MODELS/NAMES[name]
    source = folder/'fp16/model.onnx'
    metadata = folder/('tags.json' if name == 'pixai' else 'selected_tags.csv')
    for path in (source, metadata):
        check(path, checksums[str(path.relative_to(ROOT))])
    graph, weights = directory/(name+'.onnx'), directory/(name+'.weights')
    prepare(source, graph, weights, name, True)
    tags = directory/(name+'.labels')
    tags.write_text(''.join(category+'\t'+json.dumps(tag, ensure_ascii=False)+'\n'
                            for category, tag in vocabulary(name)), encoding='utf8')
    return {name:graph, name+'_weights':weights, name+'_tags':tags}


def main():
    if sys.platform!='darwin' or platform.machine()!='arm64':
        sys.exit('Build with macOS arm64 and the Apple command line tools.')
    BUILD.mkdir(exist_ok=True)
    dist = ROOT/'dist'
    dist.mkdir(exist_ok=True)
    library = prepare_runtime()
    headers, flags, notices = prepare_ffmpeg(BUILD)
    checksums = {name:digest for digest, name in
                 (line.split(None,1) for line in (ROOT/'src/tools/models.sha256').read_text().splitlines())}
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        directory = Path(tmp)
        host = compile_host(directory, library, headers, flags)
        resources = {'ort_notices':ORT/'notices', 'ffmpeg_notices':notices}
        for name in NAMES:
            resources.update(assets(name, directory, checksums))
        binary = directory/'frametag'
        package(host, binary, resources)
        subprocess.run([binary, '--help'], stdout=subprocess.DEVNULL, check=True)
        size = binary.stat().st_size
        os.replace(binary, dist/binary.name)
        print(f'{binary.name} • {size:,} bytes', flush=True)


if __name__=='__main__':
    main()
