"""Train QueryFlow4D (source-conditioned soft-mask window Flow) from paired multiview 4D scenes."""

import argparse
import math
import random
from pathlib import Path

import torch
import yaml

from datapipeline.scripts.dataset import load_pair, select_frames
from infer import run_inference
from src.model import FlowConfig, QueryFlow4D


def discover_pairs(dirs):
    return [path.parent for root in dirs for path in sorted(Path(root).rglob("pair.json"))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", "--pair_dir", dest="scene_dir")
    parser.add_argument("--frame_start", type=int, default=None)
    parser.add_argument("--num_frames", type=int)
    parser.add_argument("--output_dir", default="works/train")
    parser.add_argument("--editor_config", default="configs/queryflow.yaml")
    parser.add_argument("--editor_checkpoint")
    parser.add_argument("--resume_editor_checkpoint")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save_interval", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()

    with open(args.editor_config, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    checkpoint = cfg["tokengs_checkpoint"]
    clip_checkpoint = cfg["clip_checkpoint"]
    clip_g_checkpoint = cfg["clip_g_checkpoint"]
    editor_checkpoint = args.editor_checkpoint or cfg["editor_checkpoint"]
    steps = cfg["train_step"] if args.steps is None else args.steps
    save_interval = cfg["save_interval"] if args.save_interval is None else args.save_interval
    num_frames = cfg["sequence_length"] if args.num_frames is None else args.num_frames
    seed = cfg["random_seed"] if args.seed is None else args.seed
    lr = cfg["lr"] if args.lr is None else args.lr
    rng = random.Random(seed)
    torch.manual_seed(seed)

    pairs = [Path(args.scene_dir)] if args.scene_dir else discover_pairs(cfg["data4d_dirs"])
    print(f"Loaded {len(pairs)} 4D pairs", flush=True)

    model = (
        QueryFlow4D.from_checkpoint(args.resume_editor_checkpoint, checkpoint, clip_checkpoint, clip_g_checkpoint)
        if args.resume_editor_checkpoint else QueryFlow4D.from_config(args.editor_config, checkpoint, clip_checkpoint, clip_g_checkpoint)
    ).cuda().train()
    model.config = FlowConfig.load(args.editor_config)
    model.flow.gradient_checkpointing = True

    optimizer = torch.optim.AdamW(model.flow.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    warmup = max(1, int(cfg["warmup_ratio"] * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))),
    )

    random_frame_start = bool(cfg.get("random_frame_start", False)) and args.frame_start is None
    holdout_tail = int(cfg.get("holdout_tail_frames", 0))
    fixed_start = 0 if args.frame_start is None else args.frame_start
    seq_lengths = [args.num_frames] if args.num_frames is not None else list(cfg.get("sequence_lengths", [num_frames]))

    for step in range(steps):
        scene_path = rng.choice(pairs)
        full_pair = load_pair(scene_path)
        avail = max(1, len(full_pair.frames) - holdout_tail) if random_frame_start else len(full_pair.frames)
        step_frames = min(rng.choice(seq_lengths), avail)
        if random_frame_start:
            max_start = max(0, avail - step_frames)
            frame_start = rng.randint(0, max_start)
        else:
            frame_start = fixed_start
        pair = select_frames(full_pair, frame_start, step_frames)
        window = model.prepare_window(pair)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(window)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.flow.parameters(), cfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        print(f"step {step+1}/{steps} [{scene_path}]: {len(pair.frames)} frames, loss={loss.item():.6f}, lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
        if save_interval > 0 and (step + 1) % save_interval == 0 and step + 1 < steps:
            path = Path(editor_checkpoint)
            model.save(str(path.with_stem(f"{path.stem}_step{step+1}")))
        del loss, window

    model.save(editor_checkpoint)
    print(f"Saved editor to {editor_checkpoint}", flush=True)
    del optimizer, scheduler, model
    torch.cuda.empty_cache()
    run_inference(
        str(scene_path), str(Path(args.output_dir) / "preview"), args.editor_config,
        editor_checkpoint, frame_start=fixed_start, num_frames=num_frames,
    )


if __name__ == "__main__":
    main()
