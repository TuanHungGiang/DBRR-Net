"""Launch additional reviewer ablations with the full V4 training recipe."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from modeling.model import build_model
from train import build_parser, clean_state_dict, configure_dataset_paths, validate_args


VARIANTS = {
    "no_guidance": {"ablate_guidance": True},
    "fusion_gate_one": {"final_fusion_mode": "gate_one"},
    "fusion_sum": {"final_fusion_mode": "sum"},
    "fusion_concat": {"final_fusion_mode": "concat"},
    "detail_plain": {"detail_block_type": "plain"},
    "no_asymmetric": {"ablate_asymmetric_kernels": True},
    "cldice_off": {"cldice_weight": 0.0},
    "cldice_half": {"cldice_weight": 0.5},
    "detail_s4": {"detail_stride": 4},
    "context_s16": {"context_stride": 16},
}

FULL_ARCHITECTURE = {
    "ablate_guidance": False,
    "ablate_dappm": False,
    "ablate_detail_refinement": False,
    "ablate_strip_pooling": False,
    "ablate_asymmetric_kernels": False,
    "final_fusion_mode": "gated",
    "detail_block_type": "repvgg",
    "detail_stride": 8,
    "context_stride": 32,
}

DATA_PATH_KEYS = (
    "train_image_dir", "train_mask_dir", "train_list", "test_list",
    "val_image_dir", "val_mask_dir",
)


def read_full_recipe(path: Path) -> dict:
    checkpoint = torch.load(path, weights_only=True, map_location="meta")
    saved = checkpoint.get("args")
    if not isinstance(saved, dict) or "cldice_weight" not in saved:
        raise ValueError("Use the full V4 soft-clDice training checkpoint with saved args.")
    for key, value in FULL_ARCHITECTURE.items():
        if saved.get(key, value) != value:
            raise ValueError(f"Expected a full V4 checkpoint, but {key} differs from {value!r}.")
    state = checkpoint.get("ema")
    if not isinstance(state, dict):
        state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError("The full checkpoint needs an ema or model state dictionary.")
    model_args = argparse.Namespace(
        **{**saved, "imagenet_pretrained": False, "encoder_weights_path": None}
    )
    with torch.device("meta"):
        model = build_model(model_args)
    model.load_state_dict(clean_state_dict(state), strict=True, assign=True)
    return dict(saved)


def recipe_cli(parser: argparse.ArgumentParser, settings: dict) -> list[str]:
    command: list[str] = []
    for action in parser._actions:
        if action.dest not in settings:
            continue
        value = settings[action.dest]
        if value is None:
            continue
        option = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            command.append(option if value else action.option_strings[1])
        elif isinstance(value, bool):
            if value:
                command.append(option)
        elif isinstance(value, (tuple, list)):
            if value:
                command.extend([option, *(str(item) for item in value)])
        else:
            command.extend([option, str(value)])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-ckpt", type=Path, required=True)
    parser.add_argument(
        "--variant", nargs="+", choices=(*VARIANTS, "all"), required=True,
        help="Use all for the eight core variants; context_s16 and cldice_half are opt-ins.",
    )
    parser.add_argument("--out", type=Path, default=Path("checkpoints/reviewer_ablation"))
    parser.add_argument("--gpus", type=int, help="Defaults to the full checkpoint's world size.")
    parser.add_argument("--seed", type=int, nargs="+", help="Defaults to the full checkpoint's seed.")
    parser.add_argument("--data-root", type=Path, help="Use the same dataset at a relocated root.")
    parser.add_argument(
        "--init-ckpt", type=Path,
        help="Relocated copy of the original initialization checkpoint, when one was used.",
    )
    parser.add_argument("--encoder-weights", type=Path, help="Relocated original ResNet weights.")
    parser.add_argument("--batch-size", type=int, help="Per-GPU override for memory-limited runs.")
    parser.add_argument("--accumulation-steps", type=int, help="Override gradient accumulation.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    settings = read_full_recipe(args.full_ckpt)
    if settings.get("resume"):
        print("The full run was resumed. Verify that its original recipe matches these commands.")
    settings.pop("resume", None)
    if args.data_root:
        settings["data_root"] = str(args.data_root)
        for key in DATA_PATH_KEYS:
            settings.pop(key, None)
    if args.init_ckpt:
        settings["pretrained_checkpoint"] = str(args.init_ckpt)
    if args.encoder_weights:
        settings["encoder_weights_path"] = str(args.encoder_weights)
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
    if args.accumulation_steps is not None:
        settings["accumulation_steps"] = args.accumulation_steps
    if not args.dry_run:
        for key in ("pretrained_checkpoint", "encoder_weights_path"):
            value = settings.get(key)
            if value and not Path(value).exists():
                parser.error(f"{key} path does not exist: {value}")

    world_size = args.gpus if args.gpus is not None else int(settings.get("world_size", 1))
    if world_size < 1:
        parser.error("--gpus must be at least 1")
    if not args.dry_run and world_size > 1 and torch.cuda.device_count() < world_size:
        parser.error(f"Requested {world_size} GPUs but found {torch.cuda.device_count()}.")

    if "all" in args.variant:
        optional = {"context_s16", "cldice_half"}
        variants = [name for name in VARIANTS if name not in optional or name in args.variant]
    else:
        variants = list(dict.fromkeys(args.variant))
    if "cldice_off" in variants and float(settings["cldice_weight"]) != 0.5:
        if "cldice_half" not in variants:
            print("The full checkpoint did not use clDice=0.5. Select cldice_half for that reference.")
    seeds = args.seed or [int(settings.get("seed", 42))]
    train_parser = build_parser()
    train_file = str(Path(__file__).with_name("train.py"))
    launch = [sys.executable]
    if world_size > 1:
        launch += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world_size}"]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    for seed in dict.fromkeys(seeds):
        for variant in variants:
            output = args.out / settings["dataset"] / f"seed_{seed}" / variant
            if not args.dry_run and output.exists() and any(output.iterdir()):
                raise FileExistsError(f"Run directory already contains results: {output}")
            run_settings = {**settings, **VARIANTS[variant], "seed": seed, "save_dir": str(output)}
            options = recipe_cli(train_parser, run_settings)
            parsed = train_parser.parse_args(options)
            configure_dataset_paths(parsed)
            validate_args(parsed)
            command = [*launch, train_file, *options]
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
