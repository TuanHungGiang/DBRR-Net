"""Run reviewer ablations with the original Massachusetts notebook protocol."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import zipfile

from run_reviewer_ablation import VARIANTS


REPO = Path(__file__).resolve().parent
DATA_ROOT = Path("/kaggle/input/datasets/datnguyentien204/massachu/massachusets")
INIT_SOURCE = Path(
    "/kaggle/input/datasets/datnguyentien204/road-8-27-2026/"
    "best_calibrated_road_iou.pt"
)
OUT_ROOT = Path("/kaggle/working/reviewer_ablations_massachusetts_original_recipe")
BASE_TRAIN_ARGS = shlex.split("""
    --dataset massachusetts --test_eval_images 61
    --crop_size 1024 --batch_size 8 --accumulation_steps 1
    --epochs 100 --lr 5e-5 --dual_branch_lr_factor 0.75 --backbone_lr_factor 0.20
    --early_encoder_lr_factor 0.10 --weight_decay 1e-4 --warmup_epochs 3
    --warmup_start_factor 0.10 --min_lr_ratio 0.0 --grad_clip 5.0 --ema_decay 0.999
    --detail_channels 96 --semantic_channels 192 --dappm_channels 32
    --dappm_pool_sizes 1 2 4 8 --detail_blocks 2 2 --semantic_blocks 2 --fusion_blocks 1
    --bilateral_fusion spatial --decoder_s4_channels 64 --decoder_s2_channels 32
    --full_channels 24 --dropout 0.05 --aux_weight 0.15 --aux_start_epoch 0
    --aux_warmup_epochs 0 --skeleton_iterations 8 --road_crop_probability 0.0
    --road_occlusion_probability 0.0 --progressive_unfreeze --unfreeze_dual_branch_epoch 0
    --unfreeze_layer3_epoch 5 --unfreeze_layer2_epoch 10 --unfreeze_all_epoch 15
    --freeze_encoder_bn --val_tile_size 1024 --val_overlap 512 --val_tile_batch_size 1
    --val_interval 10 --threshold_min 0.20 --threshold_max 0.80 --threshold_step 0.02
    --num_workers 4 --prefetch_factor 2 --use_amp --channels_last
    --transfer_weights ema --seed 42 --split_seed 3407 --cldice_downsample 4
""")


def restore_checkpoint(source: Path, destination: Path) -> Path:
    if source.is_file():
        return source
    if not source.is_dir():
        raise FileNotFoundError(f"Attach the original Kaggle checkpoint input: {source}")
    data_files = list(source.rglob("data.pkl"))
    if len(data_files) != 1:
        raise ValueError(f"Expected one data.pkl under {source}, found {len(data_files)}")
    checkpoint_root = data_files[0].parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
            for file in sorted(checkpoint_root.rglob("*")):
                if file.is_file():
                    entry = Path("archive") / file.relative_to(checkpoint_root)
                    archive.write(file, entry.as_posix())
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination


def train_command(variant: str, data: Path, checkpoint: Path, output: Path) -> list[str]:
    command = [
        sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node=2", "train.py", *BASE_TRAIN_ARGS,
        "--data_root", str(data),
        "--train_image_dir", str(data / "images"),
        "--train_mask_dir", str(data / "labels"),
        "--train_list", str(data / "train.txt"),
        "--test_list", str(data / "test.txt"),
        "--pretrained_checkpoint", str(checkpoint), "--save_dir", str(output),
    ]
    variant_options = VARIANTS[variant]
    command += ["--cldice_weight", str(variant_options.get("cldice_weight", 0.5))]
    for key, value in variant_options.items():
        if key == "cldice_weight":
            continue
        command.append(f"--{key}")
        if not isinstance(value, bool):
            command.append(str(value))
    return command


def evaluation_command(data: Path, checkpoint: Path, subset: str) -> list[str]:
    return [
        sys.executable, "-u", "test_native.py", "--ckpt", str(checkpoint),
        "--dataset", "massachusetts", "--subset", subset, "--val-count", "61",
        "--weights", "ema", "--tta-mode", "flip4", "--tta-merge", "probabilities",
        "--amp", "float16", "--data-root", str(data), "--test-list", str(data / "test.txt"),
    ]


def calibrate_threshold(command: list[str], env: dict[str, str]) -> str:
    threshold = None
    with subprocess.Popen(
        command, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", bufsize=1,
    ) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                match = re.match(r"VAL-CALIBRATED threshold=(\d+(?:\.\d+)?) pooled road IoU=", line)
                if match:
                    threshold = match.group(1)
        except KeyboardInterrupt:
            process.terminate()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if threshold is None or not 0 <= float(threshold) <= 1:
        raise RuntimeError("val61 evaluation did not return a valid calibrated threshold")
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="no_guidance")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--init-source", type=Path, default=INIT_SOURCE)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = args.data_root.resolve()
    output = args.out_root.resolve() / "seed_42" / args.variant
    env = dict(os.environ, OMP_NUM_THREADS="2", TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
    if args.stage == "train":
        checkpoint = output / "initialization.pt"
        if not args.dry_run:
            if (output / "last.pt").exists():
                raise FileExistsError(f"Run already exists at {output}. Use test or another --out-root.")
            for required in (data / "images", data / "labels", data / "train.txt", data / "test.txt"):
                if not required.exists():
                    raise FileNotFoundError(required)
            checkpoint = restore_checkpoint(args.init_source.resolve(), checkpoint)
        command = train_command(args.variant, data, checkpoint, output)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=REPO, env=env, check=True)
        return

    checkpoint = output / "best_calibrated_road_iou.pt"
    if not args.dry_run and not checkpoint.is_file():
        raise FileNotFoundError(f"Run train first: {checkpoint}")
    calibration = evaluation_command(data, checkpoint, "val61") + [
        "--search-threshold", "--threshold-min", "0.20",
        "--threshold-max", "0.80", "--threshold-step", "0.02",
    ]
    print(shlex.join(calibration), flush=True)
    threshold = "<val61-threshold>" if args.dry_run else calibrate_threshold(calibration, env)
    print(f"Locked val61 threshold = {threshold}. all178 includes the 61 validation images.", flush=True)
    command = evaluation_command(data, checkpoint, "all178") + ["--thr", threshold]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=REPO, env=env, check=True)


if __name__ == "__main__":
    main()
