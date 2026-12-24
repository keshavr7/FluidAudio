"""Make `cohere_encoder_v3_ladder` for Cohere Transcribe 2.0 Nano from the published encoder.

    python -I Scripts/cohere_encoder_ladder.py <cohere_encoder_v3.mlpackage> <out dir> [<mel frames> ...]

Writes <out dir>/cohere_encoder_v3_ladder.mlpackage and compiles it to <out dir>/cohere_encoder_v3_ladder.mlmodelc: one
multifunction model with a function `enc_<ms>ms` per length, sharing one copy of the weights. The lengths are 5.12,
10.24, 20.48 and 35 s by default (512, 1024, 2048 and 3500 mel frames); the mel frame arguments replace the shorter
ones. `enc_35000ms` is the published program unchanged and the default function, so the file replaces
`cohere_encoder_v3.mlmodelc` on macOS 15 / iOS 18 or later. `CoherePipeline.loadModels` runs each window on the shortest
function that holds it.

Each function is the published program (FluidInference/cohere-transcribe-2.0-nano-coreml, q8 or f16
`cohere_encoder_v3.mlpackage`) with only the time axis changed, since the conversion code is not public:

- every tensor dimension that is a time length (3500 mel frames, then 1750, 875, 438 after each stride-2 conv) becomes
  the matching length;
- int32 shape vectors (reshape shapes, slice ends) get the same substitution;
- the time-indexed constants are rewritten: the inline mel-frame arange, the fp16 frame-index aranges, and the INT8
  RoPE cos/sin tables [1, 1, 438, 96], cut to their first rows (one quantisation scale per tensor, so the kept rows
  are unchanged).

The ops, weights, compute precision, deployment target and outputs (now [1, frames / 8, ...]) are the same. Anything
time-indexed that the script does not recognise stops it with an error. Needs coremltools 9 and Xcode's coremlcompiler.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools import libmilstoragepython as blob
from coremltools.proto import Model_pb2


def stage_lengths(b: int) -> list[int]:
    out = [b]
    for _ in range(3):
        out.append((out[-1] - 1) // 2 + 1)
    return out


SRC_LENS = stage_lengths(3500)  # [3500, 1750, 875, 438]


def respecialize(src: Path, out_dir: Path, b: int) -> Path:
    lens = stage_lengths(b)
    remap = dict(zip(SRC_LENS, lens))
    dst = out_dir / f"cohere_encoder_v3_{b}.mlpackage"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    data = dst / "Data" / "com.apple.CoreML"
    weights = data / "weights" / "weight.bin"

    spec = Model_pb2.Model()
    spec.ParseFromString((data / "model.mlmodel").read_bytes())

    def fix_type(vt) -> None:
        if vt.WhichOneof("type") != "tensorType":
            return
        for d in vt.tensorType.dimensions:
            if d.WhichOneof("dimension") == "constant" and d.constant.size in remap:
                d.constant.size = remap[d.constant.size]

    # model description
    for feat in list(spec.description.input) + list(spec.description.output):
        shape = feat.type.multiArrayType.shape
        for i, s in enumerate(shape):
            if s in remap:
                shape[i] = remap[s]
    spec.description.metadata.shortDescription = (
        spec.description.metadata.shortDescription.replace("[1,128,3500]", f"[1,128,{b}]")
        + f" (re-specialised to {b} mel frames)"
    )

    reader = blob._BlobStorageReader(str(src / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"))
    writer = blob._BlobStorageWriter(str(weights), truncate_file=False)
    rewritten = []

    func = spec.mlProgram.functions["main"]
    for inp in func.inputs:
        fix_type(inp.type)
    block = func.block_specializations[func.opset]
    for op in block.operations:
        old_dims = [[d.constant.size for d in o.type.tensorType.dimensions] for o in op.outputs]
        for o in op.outputs:
            fix_type(o.type)
        for arg in op.inputs.values():
            for bnd in arg.arguments:
                if bnd.WhichOneof("binding") == "value":
                    fix_type(bnd.value.type)
        timed = any(set(d) & set(SRC_LENS) for d in old_dims)
        for key, val in op.attributes.items():
            fix_type(val.type)
            if key == "name":
                continue
            kind = val.WhichOneof("value")
            if kind == "immediateValue":
                t = val.immediateValue.tensor
                if t.WhichOneof("value") == "ints" and len(t.ints.values) > 0:
                    vals = list(t.ints.values)
                    if timed and vals == list(range(3500)):  # the mel-frame arange
                        t.ints.values[:] = list(range(b))
                        rewritten.append(f"{op.type} {key}: arange 3500 -> {b}")
                    elif len(vals) <= 8 and any(v in remap for v in vals):  # shape vectors
                        t.ints.values[:] = [remap.get(v, v) for v in vals]
                elif timed and t.WhichOneof("value") in ("floats", "bytes") and key not in ("scale", "zero_point"):
                    raise SystemExit(f"unhandled inline time-indexed constant in {op.type} {key}")
            elif kind == "blobFileValue" and timed:
                bf = val.blobFileValue
                shape = [d.constant.size for d in val.type.tensorType.dimensions]
                n = int(np.prod(shape))
                dt = val.type.tensorType.dataType
                if op.type == "const" and dt == 10:  # FLOAT16 frame-index arange
                    old = reader.read_fp16_data(bf.offset)
                    expect = np.arange(len(old), dtype=np.float16).view(np.uint16)
                    if not np.array_equal(np.asarray(old).reshape(-1), expect):
                        raise SystemExit(f"fp16 time constant at {bf.offset} is not an arange")
                    bf.offset = writer.write_fp16_data(np.arange(n, dtype=np.float16).view(np.uint16))
                    rewritten.append(f"fp16 arange {len(old)} -> {n}")
                elif op.type == "constexpr_affine_dequantize" and key == "quantized_data":
                    old = np.asarray(reader.read_int8_data(bf.offset)).reshape(-1)
                    # [1, 1, T, 96] row-major: the first n values are the first T' rows
                    bf.offset = writer.write_int8_data(np.ascontiguousarray(old[:n]))
                    rewritten.append(f"int8 RoPE table {len(old)} -> {n} values")
                else:
                    raise SystemExit(f"unhandled time-indexed blob in {op.type} {key} dtype {dt}")
    del writer
    (data / "model.mlmodel").write_bytes(spec.SerializeToString())
    print(f"{b} frames: stage lengths {lens}; " + "; ".join(rewritten), flush=True)
    return dst


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    frames = sorted(int(a) for a in sys.argv[3:]) or [512, 1024, 2048]
    if any(f >= 3500 or f % 8 for f in frames):
        raise SystemExit("mel frame counts must be multiples of 8 below 3500")
    out_dir.mkdir(parents=True, exist_ok=True)
    package = out_dir / "cohere_encoder_v3_ladder.mlpackage"
    with tempfile.TemporaryDirectory() as tmp:
        descriptor = ct.utils.MultiFunctionDescriptor()
        names = []
        for f in frames:
            single = respecialize(src, Path(tmp), f)
            name = f"enc_{f * 10}ms"  # 10 ms per mel frame; integers only
            descriptor.add_function(str(single), src_function_name="main", target_function_name=name)
            names.append(name)
        # 35 s: the published program unchanged, and the default function.
        descriptor.add_function(str(src), src_function_name="main", target_function_name="enc_35000ms")
        names.append("enc_35000ms")
        descriptor.default_function_name = "enc_35000ms"
        shutil.rmtree(package, ignore_errors=True)
        ct.utils.save_multifunction(descriptor, str(package))
    print(f"wrote {package}: functions {names}", flush=True)
    shutil.rmtree(out_dir / "cohere_encoder_v3_ladder.mlmodelc", ignore_errors=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(out_dir)], check=True,
                   stdout=subprocess.DEVNULL)
    print(f"compiled {out_dir / 'cohere_encoder_v3_ladder.mlmodelc'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
