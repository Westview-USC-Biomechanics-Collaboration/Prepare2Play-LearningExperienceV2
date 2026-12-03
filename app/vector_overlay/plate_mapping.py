"""
Create a transformation matrix based off forceplate corners to convert
real world points to coordinates on screen.
"""

import cv2 as cv
import numpy as np
from loguru import logger

class PlateMapping:
    def __init__(self, video_path, video_view="Long"):
        # video_view is the fv_sync view name: "Long View", "Top View", "Side1 View", or "Side2 View"
        self.video_path = video_path
        self.video_view = video_view
        self.CreateTransformationMatrix()
        
    def find_corners(self):
        """
        Analyzes video and returns the average corner placement of forceplates.
        """
        view = self.video_view
        cap = cv.VideoCapture(self.video_path)
        
        if cap.get(cv.CAP_PROP_FRAME_COUNT) < 120:
            logger.info(f"Video too short or can't find video\n")
            cap.release()
            return None
        
        corners = np.zeros((4, 2), dtype=np.float32)
           
        # Setting up frame cropping dimensions
        if view == "Long":
            x_cutoff = 400
            y_cutoff = 700
        if view == "Top":
            x_cutoff = 300
            y_cutoff = 100
        if view == "Side1" or view == "Side2":
            x_cutoff = 0
            y_cutoff = 0
        
        # Yellow ranges for forceplate detection
        low_yellow = np.array([23, 50, 80])
        high_yellow = np.array([50, 255, 255])
        
        # Going through frames of first second of video
        frame_index = 0
        good_frames = 0
        while frame_index < 120:
            ret, frame = cap.read()
            if not ret:
                logger.info(f"Can't find frame\n")
                break

            # Cropping the frame (faster processing and removes noise)
            if view == "Long":
                frame = frame[y_cutoff:, x_cutoff:]
                frame = frame[:300, :1000]
            if view == "Top":
                frame = frame[y_cutoff:, x_cutoff:]
                frame = frame[:1500, :1500]
            if view == "Side1" or view == "Side2":
                frame = frame[y_cutoff:, x_cutoff:]
                frame = frame[:10000, :10000]

            # Filtering the frame to make border obvious:
            #  - Convert to HSV so we can filter yellows out
            #  - Close any gaps in the forceplate outline
            mask = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
            mask = cv.inRange(mask, low_yellow, high_yellow)
            kernel = np.ones((10, 10), np.uint8)
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
            
            # Finding the forceplate corners
            contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            
            # If there are no contours, skip this frame (forceplate not found)
            if len(contours) == 0:
                frame_index += 1
                continue            
            
            # Otherwise, take the largest contour's corners (most likely the forceplate)
            contour = max(contours, key=cv.contourArea)
            peri = cv.arcLength(contour, True)
            frame_corners = cv.approxPolyDP(contour, 0.01 * peri, True)
            
            if len(frame_corners) == 4:
                good_frames += 1
                frame_corners = frame_corners.reshape(-1, 2)
                
                # Sorting corners in clockwise order
                # Take the center of all corners, figure out angle to every corner
                # Based off angles, order in clockwise order (starting with top left)
                center_of_corners = frame_corners.mean(axis = 0)
                angles = np.arctan2(frame_corners[:, 1] - center_of_corners[1], frame_corners[:, 0] - center_of_corners[0])
                frame_corners = frame_corners[np.argsort(angles)]
                
                # Add the frame's corners to the total corners
                frame_corners = np.array(frame_corners) + [x_cutoff, y_cutoff]
                corners += frame_corners
            
            frame_index += 1


        ### IN THE FUTURE ADD A MANUAL ADJUSTMENT FOR OUTSIDE ###
        ###    DIFFICULT FINDING PLATES OUTISDE               ###
        
        if good_frames == 0:
            logger.info(f"No good frames found\n")
            cap.release()
            return None
        
        # Average out all the corners
        corners /= good_frames

        cap.release()
        
        self.corners = corners;
        return corners


    def CreateTransformationMatrix(self):
        """
        With real life points and screen pixels, create the transformation matrix.
        """
        view = self.video_view
        
        # Plates Dimensions
        #   +0.300  TL ┌──────────┐ gap ┌──────────┐ TR
        #              │ Plate 1  │     │ Plate 2  │
        #   -0.300  BL └──────────┘     └──────────┘ BR
        # 
        #     -0.902                0                +0.902
        
        
        forceplate_x = 0.902
        forceplate_y = 0.300
        
        # Getting the Corners
        forceplate_on_screen = self.find_corners()
        if forceplate_on_screen is None:
            raise ValueError(f"Force plate corners not found in {self.video_path} ({view} view)")

        # Assuming side_a looks like (and side_b is 2 then 1)
        #     forceplate 1
        #
        #     forceplate 2
        
        if view == "Side1":
            # Order: BottomLeft, TopLeft, TopRight, BottomRight
            forceplate_real_life = np.float32([[-forceplate_x, -forceplate_y],
                                                [-forceplate_x, forceplate_y],
                                                [forceplate_x, forceplate_y],
                                                [forceplate_x, -forceplate_y],])
        elif view == "Side2":
            # Order: TopRight, BottomRight, BottomLeft, TopLeft
            forceplate_real_life = np.float32([[forceplate_x, forceplate_y],
                                                [forceplate_x, -forceplate_y],
                                                [-forceplate_x, -forceplate_y],
                                                [-forceplate_x, forceplate_y]])
        else:
            # Order: TopLeft, TopRight, BottomRight, BottomLeft
            forceplate_real_life = np.float32([[-forceplate_x, forceplate_y],
                                                [forceplate_x, forceplate_y],
                                                [forceplate_x, -forceplate_y],
                                                [-forceplate_x, -forceplate_y]])
        # Create the transformation matrix
        matrix = cv.getPerspectiveTransform(forceplate_real_life, forceplate_on_screen)
        
        self.matrix = matrix
        
        
    def ConvertPressurePointToScreenCoord(self, pressure_points, force_plate):
        """
        With which forceplate and the list of pressure_points, return a list of screen coordinates
        """
        
        # pressure_points are the plate's own (Ax, Ay). The plates are mounted with their y axis
        # along the long side, so world (x, y) in the diagram above is (Ay, Ax).
        # Checked against foot positions in FBJ_MC_long04 (Long view)
        pressure_points = np.array(pressure_points, dtype=np.float32).reshape(-1, 2)[:, ::-1]

        # **Look at diagram above to see which forceplate is forceplate 1 and 2
        offset = -0.451 if force_plate == 1 else 0.451
        pressure_points = (pressure_points + [offset, 0]).astype(np.float32).reshape(-1, 1, 2)
            
        # Use transformation matrix to convert pressure points to screen pixel coords
        screen_pts = cv.perspectiveTransform(pressure_points, self.matrix)
        
        return screen_pts.reshape(-1, 2).astype(int)
    
    
    
    
# For debugging
if __name__ == "__main__":
    video_path = r"C:\Users\thelo\Downloads\Misc\testrun1.MP4"  # set to video path in laptop
    detector = PlateMapping(video_path, "Top")
    actual_corners = detector.corners
    test_points = [
        [0, 0]
    ]
    predicted_corners = detector.ConvertPressurePointToScreenCoord(test_points, 2)
    
    
    
    ### ALL OF THIS CODE IS FOR DEBUGGING PURPOSES ONLY
    cap = cv.VideoCapture(video_path)
    ret, mask = cap.read()
    
    mask = cv.cvtColor(mask, cv.COLOR_BGR2HSV)
    low_yellow = np.array([23, 50, 80])
    high_yellow = np.array([50, 255, 255])
    mask = cv.inRange(mask, low_yellow, high_yellow)
    mask_debug = mask
    mask_debug = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)

    for cx, cy in predicted_corners:
        cv.circle(mask_debug, (int(cx), int(cy)), 8, (255, 255, 0), -1)
    for i, (x, y) in enumerate(actual_corners):
        x, y = int(round(x)), int(round(y))
        cv.circle(mask_debug, (x, y), 8, (0, 0, 255), -1)
    cv.namedWindow("debug", cv.WINDOW_NORMAL)
    cv.resizeWindow("debug", 800, int(800 * mask_debug.shape[0] / mask_debug.shape[1]))
    cv.imshow("debug", mask_debug)
    cv.waitKey(0)
    cv.destroyWindow("debug")
    
    logger.info(f"actual: {actual_corners}")
    logger.info(f"predicted: {predicted_corners}")