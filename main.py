import os

from app.fv_sync import view_map
from app.main import run


def clean_path(text):
    #Dragging a file into the terminal wraps it in quotes or escapes the spaces
    return os.path.expanduser(text.strip().strip("'\"").replace("\\ ", " "))


def ask_view():
    views = {name.lower(): name for name in view_map}
    while True:
        answer = input(f"Which view is it? {list(view_map)} (shortA = Side2): ").strip().lower()
        if answer in views:
            return views[answer]
        print(f"  {answer!r} isn't a view, type one of {list(view_map)}")


def ask_file(prompt):
    while True:
        path = clean_path(input(prompt))
        if os.path.isfile(path):
            return path
        print(f"  No file at {path!r}, try again (you can drag the file into the terminal)")


def main():
    view = ask_view()
    video = ask_file("Video file path: ")
    force = ask_file("Force plate .txt file path: ")
    default_output = f"{os.path.splitext(os.path.abspath(video))[0]}_vectors.mp4"
    output = clean_path(input(f"Output video path (Enter for {default_output}): ")) or None
    manual_led = input("Pick the LED by hand instead of auto detecting it? [y/N]: ").strip().lower() in ("y", "yes")
    run(view, video, force, output, manual_led)


if __name__ == "__main__":
    main()
