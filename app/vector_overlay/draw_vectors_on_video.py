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

            #Sets start and end points for the vectors based on the force data in the dataframe
            if view.lower() == "long": 
                #Fx is the point of pressure in the x direction, Fy is the point of pressure in the y direction
                start_vector_x_fp1, start_vector_y_fp1 = self.matrix_transformation(row['FP1_Ax'], row['FP1_Ay'], 1)
            
                #Fx is the magnitude and direction of the force vector in the x direction, Fy is the magnitude and direction of the force vector in the y direction
                #FP1_Ax -> pressure point,  FP1_Fx -> Magnitude+Direction
                end_vector_x_fp1 = start_vector_x_fp1 + int(row['FP1_Fy'])

                end_vector_y_fp1 = start_vector_y_fp1 + int(row['FP1_Fz'])

                start_vector_x_fp2, start_vector_y_fp2 = self.matrix_transformation(row['FP2_Ax'], row['FP2_Ay'], 2)

                end_vector_x_fp2 = start_vector_x_fp2 + int(row['FP2_Fy'])

                end_vector_y_fp2 = start_vector_y_fp2 + int(row['FP2_Fz'])
            elif view.lower() == "top":
                start_vector_x_fp1, start_vector_y_fp1 = self.matrix_transformation(row['FP1_Ax'], row['FP1_Ay'], 1)

                end_vector_x_fp1 = start_vector_x_fp1 + int(row['FP1_Fx'])

                end_vector_y_fp1 = start_vector_y_fp1 + int(row['FP1_Fy'])

                start_vector_x_fp2, start_vector_y_fp2 = self.matrix_transformation(row['FP2_Ax'], row['FP2_Ay'], 2)

                end_vector_x_fp2 = start_vector_x_fp2 + int(row['FP2_Fx'])

                end_vector_y_fp2 = start_vector_y_fp2 + int(row['FP2_Fy'])
            elif view.lower() == "short":
                start_vector_x_fp1, start_vector_y_fp1 = self.matrix_transformation(row['FP1_Ax'], row['FP1_Ay'], 1)
            
                end_vector_x_fp1 = start_vector_x_fp1 + int(row['FP1_Fx'])

                end_vector_y_fp1 = start_vector_y_fp1 + int(row['FP1_Fz'])

                start_vector_x_fp2, start_vector_y_fp2 = self.matrix_transformation(row['FP2_Ax'], row['FP2_Ay'], 2)

                end_vector_x_fp2 = start_vector_x_fp2 + int(row['FP2_Fx'])

                end_vector_y_fp2 = start_vector_y_fp2 + int(row['FP2_Fz'])
            else:
                raise ValueError(f"Unknown view: {view!r}")

            cv2.arrowedLine(frame, (start_vector_x_fp1, start_vector_y_fp1), (end_vector_x_fp1, end_vector_y_fp1), (0, 255, 0), 2)
            cv2.arrowedLine(frame, (start_vector_x_fp2, start_vector_y_fp2), (end_vector_x_fp2, end_vector_y_fp2), (0, 0, 255), 2)
            writer.write(frame)

        writer.release()
