"""
Checks plate_mapping, copy_and_scale_force_data and draw_vectors_on_video work
together on a made up top view video with a yellow plate outline.

Run from the repo root: uv run python -m tests.test_vector_overlay
"""

import os
import tempfile

import cv2
import numpy as np
import pandas as pd

from app.vector_overlay.plate_mapping import PlateMapping
from app.vector_overlay.copy_and_scale_force_data import VectorOverlay as ForceScaler
from app.vector_overlay.draw_vectors_on_video import VectorOverlay

# Plates outline on screen, 900 x 300 px so it matches the 1.804 m x 0.6 m plates
x1, y1, x2, y2 = 500, 300, 1400, 600


def make_video(path, frames=130):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 120, (1920, 1080))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 8)  # yellow in BGR
    for _ in range(frames):
        writer.write(frame)
    writer.release()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        video_path, output_path = os.path.join(tmp, "in.mp4"), os.path.join(tmp, "out.mp4")
        make_video(video_path)

        # Center of plate 1 is a quarter of the way across the outline
        mapping = PlateMapping(video_path, "Top View")
        cx, cy = mapping.ConvertPressurePointToScreenCoord([[0, 0]], 1)[0]
        assert abs(cx - 725) <= 5 and abs(cy - 450) <= 5, (cx, cy)

        # Biggest force becomes 0.8 of the frame height
        df = pd.DataFrame({'FrameNumber': [5, 6]})
        for p in (1, 2):
            df[f'FP{p}_Ax'] = df[f'FP{p}_Ay'] = 0.0
            df[f'FP{p}_Fx'], df[f'FP{p}_Fy'], df[f'FP{p}_Fz'] = 100.0, 0.0, 1000.0
        df.loc[1, 'FP2_Fx'] = np.nan  # a missing sample must be skipped, not crash
        scaled = ForceScaler(video_path).copy_and_scale_force_data(df)
        assert scaled['FP1_Fz'].iloc[0] == int(1080 * 0.8)
        assert scaled['FP1_Fx'].iloc[0] == int(1080 * 0.8) / 10

        video = cv2.VideoCapture(video_path)
        VectorOverlay(video_path, mapping).draw_vectors_on_video(scaled, video, "Top View", output_path)
        video.release()

        # Only frame 5 is written, frame 6 has a missing value
        cap = cv2.VideoCapture(output_path)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1
        _, frame = cap.read()
        cap.release()
        # Green FP1 arrow runs right from the plate 1 center
        assert frame[cy - 3:cy + 4, cx + 20:cx + 60, 1].max() > 150


if __name__ == "__main__":
    main()
    print("ok")
