import argparse

from app.fv_sync import view_map
from app.main import run


def main():
    parser = argparse.ArgumentParser(description="Draw force plate vectors on a video.")
    parser.add_argument("view", choices=list(view_map))
    parser.add_argument("video", help="path to the video")
    parser.add_argument("force", help="path to the force plate .txt file")
    parser.add_argument("-o", "--output", help="output video path (default: <video>_vectors.mp4)")
    parser.add_argument("--manual-led", action="store_true",
                        help="click the LED yourself instead of auto detecting it")
    args = parser.parse_args()
    run(args.view, args.video, args.force, args.output, args.manual_led)


if __name__ == "__main__":
    main()
