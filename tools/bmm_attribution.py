#!/usr/bin/env python3
"""Attribute every bmm/mm in one DPA4 forward to the source line that issued it.

The device profile says *what* the GEMM shapes are; this says *where* they come from.
It runs one forward under `torch.profiler` with `with_stack=True` and `record_shapes=True`,
then groups the matmul ops by (shape, innermost `deepmd/pt/` frame):

    python3 tools/bmm_attribution.py \
        --model /root/private_data/lipengfei/model/DPA4-OMol/DPA4-Air-OMol25-100M-v20260820.pt \
        --input-npz /root/private_data/lipengfei/test_result/water_spce_3000.npz \
        --device cuda:0

Input atom_types are integer indices into the input element order, not the
model's order. Use --input-type-map O,H to declare that order explicitly; an
embedded NPZ type_map or a .metadata.json sidecar is also supported. Legacy
water inputs without either keep the original O,H assumption, with a warning.
The indices passed to DeepPot.eval are remapped through model.get_type_map().

CPU works too (`--device cpu`), just slower; shapes and source lines are identical.
The trace this project already ships (`dpa4_inference_trace.json`) was recorded without
stacks, which is why the shapes had to be attributed by arithmetic until now.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="a .pt model file")
    parser.add_argument("--input-npz", required=True,
                        help="npz with coords / atom_types / cells")
    parser.add_argument("--input-type-map", default=None,
                        help="source element order, e.g. O,H; overrides NPZ type_map "
                             "and sidecar metadata (legacy water default: O,H)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frames", type=int, default=4,
                        help="how many stack frames to keep per op")
    parser.add_argument("--top", type=int, default=25)
    return parser.parse_args(argv)


def _load_pot(model: str, device: str):
    from deepmd.infer import DeepPot

    return DeepPot(model, device=device)


def _inputs(path: str, model_type_map, input_type_map: str | None = None):
    """Map input integer indices through element names to model integer indices."""
    with np.load(path, allow_pickle=False) as data:
        coordinates = data["coords"]
        atom_types = data["atom_types"]
        cells = data.get("cells")
        source_map = data["type_map"].tolist() if "type_map" in data else None
    source = "NPZ type_map"
    if input_type_map is not None:
        source_map = [name.strip() for name in input_type_map.split(",")]
        source = "--input-type-map"
    elif source_map is None:
        metadata = Path(path).with_suffix(".metadata.json")
        if metadata.is_file():
            source_map = json.loads(metadata.read_text(encoding="utf-8")).get("type_map")
            source = str(metadata)
        if source_map is None:
            source_map = ["O", "H"]
            source = "legacy water default"
            print("warning: input has no type_map; assuming O,H. "
                  "Use --input-type-map to specify another element order.",
                  file=sys.stderr, flush=True)
    model_type_map = list(model_type_map)
    for label, labels in (("input type_map", source_map), ("model type_map", model_type_map)):
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(name, str) or not name.strip() for name in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError(f"{label} must be a nonempty list of unique element names")
    if not np.issubdtype(atom_types.dtype, np.integer) or atom_types.size == 0:
        raise ValueError("atom_types must be a nonempty integer array of input type indices")
    if np.any(atom_types < 0) or np.any(atom_types >= len(source_map)):
        raise ValueError("atom_types contains indices outside the input type_map")
    lookup = np.zeros(len(source_map), dtype=np.int32)
    mapping = {}
    for index in np.unique(atom_types):
        name = source_map[int(index)]
        if name not in model_type_map:
            raise ValueError(f"input element {name!r} is absent from the model type_map")
        lookup[int(index)] = model_type_map.index(name)
        mapping[name] = int(lookup[int(index)])
    # DeepPot.eval takes integer MODEL indices, never element-name strings.
    print(f"DeepMD atom type mapping ({source}): " + json.dumps(mapping), flush=True)
    return coordinates, cells, lookup[atom_types]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile
    except ImportError as failure:  # pragma: no cover
        print(f"torch is required: {failure}", file=sys.stderr)
        return 2

    potential = _load_pot(args.model, args.device)
    coordinates, cells, atom_types = _inputs(
        args.input_npz, potential.get_type_map(), args.input_type_map
    )
    potential.eval(coordinates, cells, atom_types)  # warming / graph build

    activities = [ProfilerActivity.CPU]
    if args.device.startswith("cuda"):
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True,
                 with_stack=True) as recorded:
        potential.eval(coordinates, cells, atom_types)

    wanted = ("aten::bmm", "aten::mm", "aten::matmul", "aten::addmm")
    by_shape: collections.Counter = collections.Counter()
    by_frame: collections.Counter = collections.Counter()
    shape_source: dict[tuple, collections.Counter] = collections.defaultdict(
        collections.Counter)

    for event in recorded.key_averages(group_by_stack_n=args.frames * 2):
        if event.key not in wanted:
            continue
        shapes = tuple(tuple(shape) for shape in (event.input_shapes or []))
        by_shape[(event.key, shapes)] += event.count
        frame = "?"
        for candidate in getattr(event, "stack", None) or []:
            text = str(candidate)
            if "deepmd/pt/" in text:
                frame = " ".join(text.split())
                break
        by_frame[(event.key, frame)] += event.count
        shape_source[shapes][frame] += event.count

    print(f"\n{'count':>6s}  {'op':12s} shape")
    for (key, shapes), count in by_shape.most_common(args.top):
        print(f"{count:6d}  {key:12s} {shapes}")

    print(f"\n{'count':>6s}  {'op':12s} source frame")
    for (key, frame), count in by_frame.most_common(args.top):
        print(f"{count:6d}  {key:12s} {frame}")

    print("\nshape -> source frame")
    for shapes, frames in sorted(shape_source.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {shapes}")
        for frame, count in frames.most_common(3):
            print(f"    {count:4d}x {frame}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
