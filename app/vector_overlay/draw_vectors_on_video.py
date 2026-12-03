import cv2
import io
import numpy as np
import pandas as pd
import time
import os
import PIL
import glob
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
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
#Arrow line thickness in pixels
arrow_thickness = 4

class VectorOverlay:
    force_scaling = 0.8

    def __init__(self, video_path, plate_mapping):
        self.plate_mapping = plate_mapping
        video = cv2.VideoCapture(video_path)
        self.frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        #Write at the input's frame rate (often 119.88, not 120) so the overlay plays at the same speed
        self.fps = video.get(cv2.CAP_PROP_FPS)
        video.release()
        
    def matrix_transformation(self, pointx, pointy, force_plate):
        #Uses the plate mapping to turn the pressure point (meters) into screen pixels
        point_x_transformed, point_y_transformed = self.plate_mapping.ConvertPressurePointToScreenCoord([[pointx, pointy]], force_plate)[0]

        return int(point_x_transformed), int(point_y_transformed)
        

    def force_graph(self, df_full, first_frame, last_frame):
        #Draw the 1200 Hz vertical force once as a panel the width of the video.
        #Returns the panel, a time (s) -> pixel x function, and the plot area's top and bottom rows
        df = df_full[(df_full['FrameNumber'] >= first_frame) & (df_full['FrameNumber'] <= last_frame)]
        width, height, dpi = self.frame_width, self.frame_height // 3, 100
        fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        #Same colors as the arrows: FP1 green, FP2 red
        ax.plot(df['Time(s)'], df['FP1_Fz'], color=(0, 0.75, 0), lw=1.5, label='Force plate 1')
        ax.plot(df['Time(s)'], df['FP2_Fz'], color=(0.9, 0, 0), lw=1.5, label='Force plate 2')
        ax.set_xlim(df['Time(s)'].iloc[0], df['Time(s)'].iloc[-1])
        ax.set_xlabel('Time (s)', fontsize=16)
        ax.set_ylabel('Vertical force (N)', fontsize=16)
        ax.tick_params(labelsize=14)
        ax.legend(loc='upper right', fontsize=14)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        canvas.draw()
        panel = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        #Matplotlib measures pixels up from the bottom, images count rows down from the top
        _, y0, _, y1 = ax.get_window_extent().extents
        to_x = lambda t: int(round(ax.transData.transform((t, 0))[0]))
        return panel, to_x, (int(height - y1), int(height - y0))

    def draw_vectors_on_video(self, df_aligned_and_scaled, df_full, video, view, output_path):
        #df_aligned_and_scaled: one scaled row per video frame (draws the arrows)
        #df_full: the raw 1200 Hz force data with fractional FrameNumber (draws the graph)
        axes = screen_axes.get(view.lower())
        if axes is None:
            raise ValueError(f"Unknown view: {view!r}, expected one of {list(screen_axes)}")
        (col_x, sign_x), (col_y, sign_y) = axes

        #Skip force rows from before the video starts or with missing force values
        df_aligned_and_scaled = df_aligned_and_scaled[df_aligned_and_scaled['FrameNumber'] >= 0]
        df_aligned_and_scaled = df_aligned_and_scaled.dropna(subset=[c for c in df_aligned_and_scaled.columns if c.startswith(('FP1_', 'FP2_'))])
        if df_aligned_and_scaled.empty:
            raise ValueError("None of the force data lines up with the video, check the sync")

        #The graph covers the same frames the output video does
        first_frame = df_aligned_and_scaled['FrameNumber'].min()
        last_frame = min(df_aligned_and_scaled['FrameNumber'].max(), video.get(cv2.CAP_PROP_FRAME_COUNT) - 1)
        panel, time_to_x, (plot_top, plot_bottom) = self.force_graph(df_full, first_frame, last_frame)

        #Video that the frames with vectors get saved to, with the graph under the frame
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps,
                                 (self.frame_width, self.frame_height + panel.shape[0]))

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
                cv2.arrowedLine(frame, start, end, color, arrow_thickness)

            #Line on the graph at this frame's moment
            graph = panel.copy()
            x = time_to_x(row['Time(s)'])
            cv2.line(graph, (x, plot_top), (x, plot_bottom), (0, 0, 0), 2)
            writer.write(np.vstack([frame, graph]))

        writer.release()
