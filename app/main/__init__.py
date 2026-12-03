"""
Main Pipeline

Connecting all the individual modules into one place for now:
  1. fv_sync lines the force plate data up with the video frames
  2. vector_overlay.PlateMapping finds the plates and then pressure points become pixels
  3. vector_overlay.VectorOverlay scales the forces and draws them on every frame
"""

import os

import cv2

from ..fv_sync import sync, pick_led_center
from ..vector_overlay.plate_mapping import PlateMapping
from ..vector_overlay.copy_and_scale_force_data import VectorOverlay as ForceScaler
from ..vector_overlay.draw_vectors_on_video import VectorOverlay

# Below this alignment (correlation, -1 to 1) the auto LED detection is voided and it goes to manual 
min_auto_correlation = 0.85


def run(view: str, video_path: str, force_path: str, output_path: str = None,
        manual_led: bool = False) -> str:
    #Make a vector overlay and return the path of the overlay
    video_path = os.path.abspath(video_path)
    output_path = output_path or f"{os.path.splitext(video_path)[0]}_vectors.mp4"

    led_center = pick_led_center(video_path, view) if manual_led else None
    parent_path, video_file = os.path.split(video_path)
    _, df_frames, _, r = sync(view, parent_path, video_file, os.path.abspath(force_path), led_center)

    #If the auto detected LED lines up poorly, pick the LED by hand and sync again
    if led_center is None and r < min_auto_correlation:
        print(f"[{view}] alignment r = {r:.2f} is below {min_auto_correlation}, pick the LED by hand")
        led_center = pick_led_center(video_path, view)
        if led_center is not None:
            _, df_frames, _, r = sync(view, parent_path, video_file, os.path.abspath(force_path), led_center)
    
    plate_mapping = PlateMapping(video_path, view)
    df_scaled = ForceScaler(video_path).copy_and_scale_force_data(df_frames)
    video = cv2.VideoCapture(video_path)
    long_view = LongViewVectorOverlay()
    top_view = TopViewVectorOverlay()
    shortA_view = ShortAViewVectorOverlay()
    shortB_view = ShortBViewVectorOverlay()
    if view.lower() == "long" :
      long_view(video_path, plate_mapping).draw_vectors_on_video(df_scaled, video, output_path)
    if view.lower() == "top" :
      top_view(video_path, plate_mapping).draw_vectors_on_video(df_scaled, video, output_path)
    if view.lower() == "shortA" :
      shortA_view(video_path, plate_mapping).draw_vectors_on_video(df_scaled, video, output_path)
    elif view.lower() == "shortB" :
      shortB_view(video_path, plate_mapping).draw_vectors_on_video(df_scaled, video, output_path)
    video.release()
    print(f"[{view}] vector overlay saved to {output_path}")
    return output_path
