"""Command line: python -m crack_detector photo.jpg --output annotated.jpg"""

import argparse
import sys
from pathlib import Path

import cv2

from .inference import CrackDetector, draw
from .model import DEFAULT_WEIGHTS

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m crack_detector", description="Find cracks in a photo or video of concrete."
    )
    parser.add_argument("input", type=Path, help="image or video file")
    parser.add_argument("-o", "--output", type=Path, help="where to save an annotated copy")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="model weights (.safetensors)")
    parser.add_argument("--device", help="cpu, cuda or mps (default: best available)")
    parser.add_argument("--threshold", type=float, default=0.5, help="crack probability a patch needs (default 0.5)")
    parser.add_argument(
        "--min-patches",
        type=int,
        default=4,
        help="cracked patches needed to call a photo cracked (default 4, or a quarter of a small photo)",
    )
    parser.add_argument("--every", type=float, default=1.0, help="video only: seconds between analysed frames")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"No such file: {args.input}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        detector = CrackDetector(args.weights, args.device, args.threshold, args.min_patches)
        if args.input.suffix.lower() in VIDEO_SUFFIXES:
            results = []
            for seconds, result in detector.detect_video(args.input, args.output, args.every):
                print(f"{seconds:7.1f}s  {result.summary()}")
                results.append(result)
            print(f"Cracks seen in {sum(r.is_cracked for r in results)} of {len(results)} analysed frames")
        else:
            result = detector.detect_file(args.input)
            print(result.summary())
            if args.output and not cv2.imwrite(str(args.output), draw(result.image, result)):
                raise ValueError(f"Could not write {args.output}")
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if args.output:
        print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
