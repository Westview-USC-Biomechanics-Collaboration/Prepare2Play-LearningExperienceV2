import cv2
import io
import numpy as np
import pandas as pd
import time
import os
import PIL
import glob
from matplotlib import pyplot as plt
from scipy import signal
from scipy.stats import cumfreq
from scipy import ndimage, datasets

#Which scaled force column (and sign) moves the arrow right (screen x) and down (screen y) in each view.
#The plates report the force ON the plate with z pointing down and y along the plates, so the ground
#reaction force we draw is the opposite: along the plates = -Fy, across = -Fx, up = +Fz.
#Screen y points down, so up on screen is -Fz. Long checked on FBJ_MC_long04, the rest follow
#the corner order in PlateMapping.CreateTransformationMatrix
screen_axes = {
    "long":  (('Fy', -1), ('Fz', -1)),
    "top":   (('Fy', -1), ('Fx', +1)),
    "side1": (('Fx', -1), ('Fz', -1)),
    "side2": (('Fx', +1), ('Fz', -1)),
}
#Scaled Fz (pixels) below this means nobody is standing on the plate, about 1% of the biggest force
min_load_px = 5

class VectorOverlay:
    fps_annotated = 120
    force_scaling = 0.8

    def __init__(self, video_path, plate_mapping):
        self.plate_mapping = plate_mapping
        video = cv2.VideoCapture(video_path)
        self.frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        video.release()
        
    def matrix_transformation(self, pointx, pointy, force_plate):
        #Uses the plate mapping to turn the pressure point (meters) into screen pixels
        point_x_transformed, point_y_transformed = self.plate_mapping.ConvertPressurePointToScreenCoord([[pointx, pointy]], force_plate)[0]

        return int(point_x_transformed), int(point_y_transformed)
        

    def draw_vectors_on_video(self, df_aligned_and_scaled, video, view, output_path):
        axes = screen_axes.get(view.lower())
        if axes is None:
            raise ValueError(f"Unknown view: {view!r}, expected one of {list(screen_axes)}")
        (col_x, sign_x), (col_y, sign_y) = axes

        #Video that the frames with vectors get saved to
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps_annotated, (self.frame_width, self.frame_height))
        #Skip force rows from before the video starts or with missing force values
        df_aligned_and_scaled = df_aligned_and_scaled[df_aligned_and_scaled['FrameNumber'] >= 0]
        df_aligned_and_scaled = df_aligned_and_scaled.dropna(subset=[c for c in df_aligned_and_scaled.columns if c.startswith(('FP1_', 'FP2_'))])

        for index, row in df_aligned_and_scaled.iterrows():

            video.set(cv2.CAP_PROP_POS_FRAMES, int(row['FrameNumber']))
            ret, frame = video.read()
            if not ret:
                break

            #FP1 green, FP2 red (BGR)
            for plate, color in ((1, (0, 255, 0)), (2, (0, 0, 255))):
                p = f'FP{plate}_'
                #Nobody on the plate, so the pressure point is noise (it can be meters off the plate)
                if row[p + 'Fz'] < min_load_px:
                    continue
                #Ax, Ay is the pressure point in meters, the arrow starts there
                start = self.matrix_transformation(row[p + 'Ax'], row[p + 'Ay'], plate)
                end = (start[0] + int(sign_x * row[p + col_x]), start[1] + int(sign_y * row[p + col_y]))
                cv2.arrowedLine(frame, start, end, color, 2)
            writer.write(frame)

        writer.release()
