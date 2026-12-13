"""Run pinned native FastSurferVINN inference without FreeSurfer or a container."""

import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from typing import Annotated

import typer

from ._nifti import Geometry, _header, resolved_input


OUTPUTS = {
    "--asegdkt_segfile": "segmentation.nii.gz",
    "--conformed_name": "conformed.nii.gz",
    "--brainmask_name": "brain-mask.nii.gz",
    "--aseg_name": "aseg.nii.gz",
    "--seg_log": "inference.log",
}
app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def voxel_size(text):
    if text == "min":
        return text
    try:
        value = float(text)
    except ValueError as error:
        raise typer.BadParameter("use min or a number in (0, 1]") from error
    if not 0 < value <= 1:
        raise typer.BadParameter("use min or a number in (0, 1]")
    return str(value)


def build_command(args):
    source = Path(__file__).resolve().parent.parent
    models = Path(os.environ.get("VINN_MODEL_DIR") or source / "checkpoints")
    required = [
        source / "FastSurferCNN/run_prediction.py",
        source / "FastSurferCNN/config/FreeSurferColorLUT.txt",
        *(source / f"FastSurferCNN/config/FastSurferVINN_{plane}.yaml" for plane in ("axial", "coronal", "sagittal")),
        *(models / f"aparc_vinn_{plane}_v2.0.0.pkl" for plane in ("axial", "coronal", "sagittal")),
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"VINN asset missing: {path}. Run scripts/prepare-models; no automatic downloads.")
    command = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "FastSurferCNN.run_prediction",
        "--t1",
        str(args.t1),
        "--sid",
        args.output_dir.name,
        "--sd",
        str(args.output_dir.parent),
        "--device",
        args.device,
        "--viewagg_device",
        args.viewagg_device,
        "--threads",
        str(args.threads),
        "--batch_size",
        str(args.batch_size),
        "--vox_size",
        "any" if args.keepgeom else args.vox_size,
        "--orientation",
        "native" if args.keepgeom else "lia",
        "--image_size",
        "fov" if args.keepgeom else "auto",
    ]
    for option, name in OUTPUTS.items():
        command += [option, str(args.output_dir / name)]
    for suffix, plane in (("ax", "axial"), ("cor", "coronal"), ("sag", "sagittal")):
        command += [f"--ckpt_{suffix}", str(models / f"aparc_vinn_{plane}_v2.0.0.pkl")]
        command += [f"--cfg_{suffix}", str(source / f"FastSurferCNN/config/FastSurferVINN_{plane}.yaml")]
    command += ["--lut", str(source / "FastSurferCNN/config/FreeSurferColorLUT.txt")]
    return command


def run(args):
    args.t1 = args.t1.expanduser().resolve()
    # Do not resolve the destination before checking for a dangling symlink.
    args.output_dir = args.output_dir.expanduser().absolute()
    if not args.t1.is_file():
        raise ValueError(f"T1 input not found: {args.t1}")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise ValueError(f"Output already exists; choose a new directory: {args.output_dir}")
    command = build_command(args)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        if args.t1.name.lower().endswith((".nii", ".nii.gz")):
            _header(args.t1, args.geometry)
        elif args.geometry != "auto":
            raise ValueError("geometry selection requires NIfTI")
        return 0
    with resolved_input(args.t1, args.geometry) as source:
        return _predict(args, command, source)


def _predict(args, command, source):
    for key in ("PYTHONHOME", "PYTHONPATH", "FASTSURFER_HOME", "FREESURFER_HOME"):
        os.environ.pop(key, None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    from FastSurferCNN.run_prediction import main as predict, make_parser
    from FastSurferCNN.utils.logging import setup_logging

    options = make_parser().parse_args(command[5:])
    options.orig_name = str(source)
    if options.device in ("cuda", "auto"):
        import torch

        if torch.cuda.is_available():
            # Bare cuda enables upstream DataParallel when several GPUs are visible.
            options.device = f"cuda:{torch.cuda.current_device()}"
        elif options.device == "cuda":
            raise ValueError("CUDA unavailable; use --device cpu to opt into CPU inference")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(options.log_name)
    result = predict(**vars(options))
    if result:
        print(f"VINN failed ({result}); partial outputs retained: {args.output_dir}", file=sys.stderr)
        return result if isinstance(result, int) and result > 0 else 1
    for name in OUTPUTS.values():
        path = args.output_dir / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"VINN returned success but output is missing or empty: {path}")
    print(f"VINN outputs: {args.output_dir}")
    return 0


@app.command(
    help="Native VINN segmentation. No container, FreeSurfer, N4, lesion filling, or surfaces.",
    epilog=(
        "Outputs: segmentation.nii.gz (DKT+aseg labels), conformed.nii.gz, "
        "brain-mask.nii.gz, aseg.nii.gz, inference.log. Default: LIA/isotropic conforming. "
        "The brain mask is standard VINN extraction, not the SynthStrip hybrid. "
        "Keep full-head input. Use a NEW output directory."
    ),
)
def main(
    ctx: typer.Context,
    t1: Annotated[Path, typer.Option("--t1", help="Full-head T1-weighted image", rich_help_panel="Inputs")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="New directory for flat image outputs", rich_help_panel="Outputs")
    ],
    geometry: Geometry = "auto",
    device: Annotated[str, typer.Option(help="cuda, cuda:N, cpu, or auto", rich_help_panel="Inference")] = "cuda",
    viewagg_device: Annotated[
        str, typer.Option("--viewagg-device", help="Device for combining views", rich_help_panel="Inference")
    ] = "cpu",
    threads: Annotated[int, typer.Option(min=1, help="CPU thread budget", rich_help_panel="Inference")] = 4,
    batch_size: Annotated[
        int, typer.Option("--batch-size", min=1, help="Slices per inference batch", rich_help_panel="Inference")
    ] = 1,
    vox_size: Annotated[
        str,
        typer.Option("--vox-size", callback=voxel_size, help="min or target mm in (0, 1]", rich_help_panel="Geometry"),
    ] = "min",
    keepgeom: Annotated[
        bool,
        typer.Option(
            "--keepgeom",
            help="Preserve native output grid; anisotropic support is experimental",
            rich_help_panel="Geometry",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate paths and print command without writing", rich_help_panel="Outputs"),
    ] = False,
):
    if keepgeom and getattr(ctx.get_parameter_source("vox_size"), "name", None) == "COMMANDLINE":
        raise typer.BadParameter("--keepgeom and --vox-size are mutually exclusive")
    args = SimpleNamespace(
        t1=t1,
        geometry=geometry,
        output_dir=output_dir,
        device=device,
        viewagg_device=viewagg_device,
        threads=threads,
        batch_size=batch_size,
        vox_size=vox_size,
        keepgeom=keepgeom,
        dry_run=dry_run,
    )
    try:
        code = run(args)
    except (OSError, ValueError) as error:
        print(f"vinn: {error}", file=sys.stderr)
        raise typer.Exit(1) from error
    raise typer.Exit(code)


cli = app
