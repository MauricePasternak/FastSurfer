"""Resolve coded NIfTI geometry locally, without reorienting or sampling voxels."""

import shutil
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import nibabel as nib
import numpy as np

Geometry = Literal["auto", "sform", "qform"]


def _half_turn(header, sform):
    # Near 180 degrees NIfTI-1 stores only the vector part of the quaternion.
    # One float32 rounding step can drive the reconstructed scalar to zero.
    if isinstance(header, nib.Nifti2Header) or header["pixdim"][0] != np.sign(np.linalg.det(sform[:3, :3])):
        return False
    axes = sform[:3, :3] / nib.affines.voxel_sizes(sform)
    if np.max(np.abs(axes.T @ axes - np.eye(3))) > 3e-6:
        return False
    encoded = header.copy()
    encoded.set_qform(sform)  # Comparison only; retain the original sform.
    q, s = header.get_qform_quaternion(), encoded.get_qform_quaternion()
    if max(q[0], s[0]) > 0.002:
        return False
    if q[0] == s[0] == 0 and np.dot(q, s) < 0:
        s = -s
    return np.max(np.abs(q[1:] - s[1:])) <= np.finfo(np.float32).eps


def select_form(header, geometry="auto"):
    """Return the form to isolate, or None if the header is already unambiguous."""
    spacing = header["pixdim"][1:4]
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("invalid NIfTI voxel spacing")
    forms = {}
    for name in ("qform", "sform"):
        code = int(header[f"{name}_code"])
        if code not in nib.nifti1.xform_codes.value_set():
            raise ValueError(f"invalid {name} code {code}")
        if code and geometry in ("auto", name):
            affine = getattr(header, f"get_{name}")()
            if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) < 3:
                raise ValueError(f"invalid coded {name}")
            forms[name] = affine
    if geometry != "auto":
        if geometry not in forms:
            raise ValueError(f"no coded {geometry}")
        return geometry
    if not forms:
        raise ValueError("no coded qform or sform")
    if len(forms) == 1:
        if "sform" in forms and not np.allclose(nib.affines.voxel_sizes(forms["sform"]), spacing, rtol=1e-6, atol=0):
            return "sform"
        return None

    q, s = forms["qform"], forms["sform"]
    scale = {"meter": 1000, "micron": 0.001, "mm": 1, "unknown": 1}[header.get_xyzt_units()[0]]
    shape = header.get_data_shape()[:3]
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("expected three spatial axes")
    corners = list(product(*[(-0.5, n - 0.5) for n in shape]))
    offsets = nib.affines.apply_affine(q - s, corners) * scale
    distance = np.linalg.norm(offsets, axis=1).max()
    unit = min(1.0, float(spacing.min()) * scale)
    if distance <= 1e-4 * unit:
        return None
    if (
        header["qform_code"] == header["sform_code"]
        and np.linalg.norm(q[:3, 3] - s[:3, 3]) * scale <= 0.001 * unit
        and np.allclose(nib.affines.voxel_sizes(s), spacing, rtol=5e-5, atol=0)
        and np.linalg.det(q[:3, :3]) * np.linalg.det(s[:3, :3]) > 0
    ):
        local = np.linalg.norm(q[:3, :3] - s[:3, :3], axis=0) / spacing
        if (distance <= 0.01 * unit and local.max() <= 5e-5) or (distance <= 0.5 * unit and _half_turn(header, s)):
            return "sform"
    raise ValueError(
        f"conflicting qform and sform ({distance:.6g} mm at field-of-view corners); "
        "verify the coordinate frame and explicitly select sform or qform"
    )


def _header(path, geometry):
    # Inspect the fixed header before NiBabel can silently repair codes or pixdim.
    try:
        with nib.openers.ImageOpener(path, "rb") as stream:
            raw = stream.read(540)
        cls = nib.Nifti2Header if raw[4:7] == b"n+2" else nib.Nifti1Header
        if len(raw) < cls.sizeof_hdr:
            raise ValueError("truncated NIfTI header")
        header = cls(raw[:cls.sizeof_hdr], check=False)
        selected = select_form(header, geometry)
    except (ValueError, KeyError, nib.spatialimages.HeaderDataError) as error:
        raise ValueError(f"{path}: {error}") from error
    return header, selected


@contextmanager
def resolved_input(path, geometry="auto"):
    """Give file-based readers a single frame; preserve extensions and raw samples."""
    path = Path(path)
    if not str(path).lower().endswith((".nii", ".nii.gz")):
        if geometry != "auto":
            raise ValueError(f"{path}: geometry selection requires NIfTI")
        yield path
        return
    header, selected = _header(path, geometry)
    if selected is None:
        yield path
        return
    if selected == "qform":
        header["sform_code"] = 0
    else:
        header["qform_code"] = 0
        # Preserve exact pixdim on oblique grids: a one-ULP change can drop
        # a plane when an isotropic reslicer truncates the output size.
        spacing = nib.affines.voxel_sizes(header.get_sform())
        if not np.allclose(spacing, header["pixdim"][1:4], rtol=1e-6, atol=0):
            header["pixdim"][1:4] = spacing
    with TemporaryDirectory(prefix="nifti-") as tmp:
        staged = Path(tmp) / path.name
        with nib.openers.ImageOpener(path, "rb") as src, nib.openers.ImageOpener(staged, "wb") as dst:
            src.read(header.sizeof_hdr)
            dst.write(header.binaryblock)
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        yield staged
