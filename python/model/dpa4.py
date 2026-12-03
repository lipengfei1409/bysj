"""DeepMD-backed inference facade.

DeepMD-kit owns the DPA4/SeZM model graph, checkpoint loading, neighbour lists,
energy, forces and virial; this module only wraps ``deepmd.infer.DeepPot`` with
the small lifecycle helpers the project's scripts use: ``predict``/``__call__``
aliases on top of ``eval``, and a ``close()``/context-manager pair.

The fused operator seams (gie, rmsnorm, the segmented operators, slot, grid_pair
and the SO(2) envelope reduction) were removed from this project together with
their kernels.  The ``fused=`` and ``so2_conv=`` arguments stay on the class so an
old call site fails with a sentence instead of silently running unpatched.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _create_deep_pot(model_file: str, **kwargs: Any) -> Any:
    """Load DeepMD lazily so importing this adapter has no DeepMD dependency."""
    try:
        from deepmd.infer import DeepPot
    except ImportError as error:
        raise RuntimeError(
            "DPA4Model requires an installed DeepMD-kit with the PyTorch "
            "inference backend."
        ) from error
    return DeepPot(model_file, **kwargs)


def _backend_name(deep_pot: Any) -> str:
    backend = getattr(deep_pot, "deep_eval", None)
    module_name = type(backend).__module__
    parts = module_name.split(".")
    if len(parts) >= 2 and parts[0] == "deepmd":
        return parts[1]
    return "unknown"


class DPA4Model:
    """``DeepPot`` facade with a forward-compatible lifecycle.

    Parameters
    ----------
    model_file
        A model artifact supported by ``deepmd.infer.DeepPot``.
    fused
        Only ``None``/``False`` are accepted: the fused operator seams were
        removed from this project, so requesting them is an error rather than a
        silently unpatched run.
    **deepmd_kwargs
        Keyword arguments forwarded to :class:`deepmd.infer.DeepPot`.

    Notes
    -----
    This project's "CUDA" tensors use PyTorch's ``device="cuda"`` API on a
    HIP/DCU backend; they are not NVIDIA CUDA kernels.
    """

    def __init__(
        self,
        model_file: str | os.PathLike[str],
        *,
        fused: Any = None,
        so2_conv: str = "off",
        **deepmd_kwargs: Any,
    ) -> None:
        self.model_file = str(Path(model_file).expanduser())
        for removed, hint in (
            ("tilelang_ops", "drop the argument; TileLang dispatch was removed from this project"),
            ("native_ops", "drop the argument; the native operator seams were removed"),
        ):
            if removed in deepmd_kwargs:
                raise RuntimeError(
                    f"{removed} was removed from DPA4Model: {hint}; "
                    "an old call site should fail loudly instead of being "
                    "forwarded to DeepPot"
                )
        if fused:
            raise RuntimeError(
                "fused operator seams were removed from this project together "
                "with their kernels (gie, rmsnorm, segment, slot, grid_pair); "
                "pass fused=None or fused=False"
            )
        # The translated (hipified) SO(2) convolution was removed: it measured
        # 0.80x the dense path, so it is no longer built or routed.  The argument
        # stays, and only "off" is accepted, so an old call site fails with a
        # sentence instead of a TypeError on an unexpected keyword.
        if so2_conv != "off":
            raise ValueError(
                f"so2_conv={so2_conv!r} is no longer supported: the translated "
                "SO(2) convolution was removed from this project (measured 0.80x "
                "the dense path)"
            )
        self.so2_conv = so2_conv
        self.fused_seams = None
        self._deep_pot = _create_deep_pot(self.model_file, **deepmd_kwargs)
        self.backend = _backend_name(self._deep_pot)

    def eval(
        self,
        coords: Any,
        cells: Any,
        atom_types: Any,
        *,
        atomic: bool = False,
        fparam: Any = None,
        aparam: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Evaluate energy, forces and virial using DeepMD's public API."""
        return self._deep_pot.eval(
            coords,
            cells,
            atom_types,
            atomic=atomic,
            fparam=fparam,
            aparam=aparam,
            **kwargs,
        )

    predict = eval
    __call__ = eval

    def get_rcut(self) -> float:
        return self._deep_pot.get_rcut()

    def get_type_map(self) -> list[str]:
        return self._deep_pot.get_type_map()

    def get_ntypes(self) -> int:
        return self._deep_pot.get_ntypes()

    def get_model_def_script(self) -> Any:
        return self._deep_pot.get_model_def_script()

    def close(self) -> None:
        close = getattr(self._deep_pot, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> DPA4Model:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"DPA4Model(model_file={self.model_file!r}, backend={self.backend!r})"
        )


__all__ = ["DPA4Model"]
