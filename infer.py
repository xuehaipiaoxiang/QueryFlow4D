"""Edit a multiview 4D scene with QueryFlow4D."""

import argparse
import yaml

from datapipeline.scripts.dataset import load_pair, select_frames
from src.model import QueryFlow4D


def run_inference(
    scene_dir: str, output_dir: str, editor_config: str, editor_checkpoint: str,
    prompt: str | None = None, frame_index: int | None = None,
    frame_start: int = 0, num_frames: int | None = None, euler_steps: int | None = None,
):
    with open(editor_config, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    model = QueryFlow4D.from_checkpoint(
        editor_checkpoint, cfg["tokengs_checkpoint"], cfg["clip_checkpoint"], cfg["clip_g_checkpoint"]
    ).cuda().eval()
    if euler_steps is not None:
        model.config.euler_steps = euler_steps
    pair = load_pair(scene_dir)
    if num_frames is not None:
        pair = select_frames(pair, frame_start, num_frames)
    frames = [frame_index] if frame_index is not None else None
    model.infer(pair, pair.instruction if prompt is None else prompt, output_dir, frames)
    print(f"Saved scene to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", "--pair_dir", dest="scene_dir", required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--output_dir", default="works/infer")
    parser.add_argument("--editor_config", default="configs/queryflow.yaml")
    parser.add_argument("--editor_checkpoint")
    parser.add_argument("--euler_steps", type=int)
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--num_frames", type=int)
    parser.add_argument("--frame_index", type=int)
    args = parser.parse_args()
    with open(args.editor_config, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    run_inference(
        args.scene_dir, args.output_dir, args.editor_config,
        args.editor_checkpoint or cfg["editor_checkpoint"],
        args.prompt, args.frame_index, args.frame_start, args.num_frames, args.euler_steps,
    )


if __name__ == "__main__":
    main()
