"""
Checks app.main.run falls back to the manual LED picker when the auto sync's
alignment r is below min_auto_correlation, and skips it when r is good.

Run from the repo root: uv run python -m tests.test_main_fallback
"""

import app.main as pipeline


class Stop(Exception):
    pass


def run_with(r_values):
    calls = {'sync': [], 'picked': 0}

    def fake_sync(view, parent_path, video_file, force_file, led_center):
        calls['sync'].append(led_center)
        return 0, None, None, r_values[len(calls['sync']) - 1]

    def fake_pick(video_path, view):
        calls['picked'] += 1
        return (100, 200)

    def stop(*args):
        raise Stop  # end the run before it needs a real video

    pipeline.sync, pipeline.pick_led_center, pipeline.PlateMapping = fake_sync, fake_pick, stop
    try:
        pipeline.run("Top View", "trial1.mp4", "trial1.txt")
    except Stop:
        pass
    return calls


def main():
    # Good alignment: no picker, one sync
    calls = run_with([0.95])
    assert calls == {'sync': [None], 'picked': 0}, calls

    # Bad alignment: picker opens, sync reruns with the picked center
    calls = run_with([0.5, 0.9])
    assert calls == {'sync': [None, (100, 200)], 'picked': 1}, calls


if __name__ == "__main__":
    main()
    print("ok")
