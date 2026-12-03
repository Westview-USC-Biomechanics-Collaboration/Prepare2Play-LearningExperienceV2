"""
Main Pipeline

Connecting all the individual modules into one place for now:
  1. fv_sync lines the force plate data up with the video frames
  2. vector_overlay.PlateMapping finds the plates and then pressure points become pixels
  3. vector_overlay.VectorOverlay scales the forces and draws them on every frame,
     with a 1200 Hz force-time graph under the video
"""

import os

import cv2

from ..fv_sync import sync, pick_led_center
from ..vector_overlay.plate_mapping import PlateMapping
from ..vector_overlay.copy_and_scale_force_data import VectorOverlay as ForceScaler
from ..vector_overlay.draw_vectors_on_video import VectorOverlay

#Below this alignment (correlation, -1 to 1) the auto LED detection is voided and it goes to manual
min_auto_correlation = 0.85


def run(view: str, video_path: str, force_path: str, output_path: str = None,
        manual_led: bool = False) -> str:
    #Make a vector overlay and return the path of the overlay
    #Full path so the video can be found no matter where the code is run from
    video_path = os.path.abspath(video_path)
    #No output path given, so save next to the video as <video>_vectors.mp4
    output_path = output_path or f"{os.path.splitext(video_path)[0]}_vectors.mp4"

    #Click the LED yourself if asked to, otherwise None lets sync find it automatically
    led_center = pick_led_center(video_path, view) if manual_led else None
    #Split the path into the folder and the file name, which is what sync takes
    parent_path, video_file = os.path.split(video_path)
    #Line the force data up with the video:
    #df_frames is one force row per video frame (every 10th 1200 Hz row), used for the arrows
    #df_full is all of the 1200 Hz force rows, used for the graph
    #r is how well the LED signals match (1 is perfect)
    _, df_frames, df_full, r = sync(view, parent_path, video_file, os.path.abspath(force_path), led_center)

    #If the auto detected LED lines up poorly, pick the LED by hand and sync again
    if led_center is None and r < min_auto_correlation:
        #Tell the user why the LED picker window is opening
        print(f"[{view}] alignment r = {r:.2f} is below {min_auto_correlation}, pick the LED by hand")
        #Open the picker so the user can click the LED
        led_center = pick_led_center(video_path, view)
        #Only sync again if the user actually picked a spot (closing the window gives None)
        if led_center is not None:
            #Same sync as above but with the hand picked LED center
            _, df_frames, df_full, r = sync(view, parent_path, video_file, os.path.abspath(force_path), led_center)

    #Find the yellow plate outline so pressure points (meters) can be turned into pixels
    plate_mapping = PlateMapping(video_path, view)
    #Scale the forces to pixels so the biggest force is 0.8 of the frame height
    df_scaled = ForceScaler(video_path).copy_and_scale_force_data(df_frames)
    #Open the video so frames can be read and drawn on
    video = cv2.VideoCapture(video_path)
    #Draw the arrows and the force graph on every frame and save the new video
    VectorOverlay(video_path, plate_mapping).draw_vectors_on_video(df_scaled, df_full, video, view, output_path)
    #Close the video file
    video.release()
    #Tell the user where the overlay was saved
    print(f"[{view}] vector overlay saved to {output_path}")
    #Return the path so other code can use the overlay
    return output_path
