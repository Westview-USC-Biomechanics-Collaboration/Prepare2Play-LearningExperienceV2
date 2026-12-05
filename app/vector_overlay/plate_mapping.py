"""
Create a transformation matrix based off forceplate corners to convert
real world points to coordinates on screen.
"""

import cv2 as cv
import numpy as np
from loguru import logger

class PlateMapping:
    # Tuning values for forceplate detection
    LOW_YELLOW = np.array([23, 50, 80])
    HIGH_YELLOW = np.array([50, 255, 255])
    GAP_CLOSING_SIZE = 51  # Use odd numbers only

    # Frame cropping dimensions per view: (x crop, y crop, width, height)
    CROPS = {
        "Long": (400, 700, 1000, 300),
        "Top": (300, 100, 1500, 1500),
        "Side1": (200, 200, 1700, 1800),
        "Side2": (200, 200, 1700, 1800),
    }

    def __init__(self, video_path, video_view="Long"):
        self.video_path = video_path
        self.video_view = video_view
        # These stay None if the forceplate can't be found
        self.corners = None
        self.matrix = None
        self.CreateTransformationMatrix()

    def find_corners(self):
        """
        Analyzes video and returns the average corner placement of forceplates.
        """
        cap = cv.VideoCapture(self.video_path)
        
        if cap.get(cv.CAP_PROP_FRAME_COUNT) < 120:
            logger.info(f"Video too short or can't find video\n")
            cap.release()
            return None
        
        corners = np.zeros((4, 2), dtype=np.float32)
           
        # Setting up frame cropping dimensions
        x_cutoff, y_cutoff, _, _ = self.CROPS[self.video_view]
        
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
            x, y, width, height = self.CROPS[self.video_view]
            frame = frame[y:y + height, x:x + width]

            # Filtering the frame to make border obvious:
            #  - Convert to HSV so we can filter yellows out
            #  - Close any gaps in the forceplate outline
            mask = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
            mask = cv.inRange(mask, self.LOW_YELLOW, self.HIGH_YELLOW)
            #    (round kernel, since a square one can't fill diagonal gaps at the corners)
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (self.GAP_CLOSING_SIZE, self.GAP_CLOSING_SIZE))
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
    predicted_corners = None
    if detector.matrix is not None:
        predicted_corners = detector.ConvertPressurePointToScreenCoord(test_points, 2)
    
    
    
    ### ALL OF THIS CODE IS FOR DEBUGGING PURPOSES ONLY
    cap = cv.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise SystemExit(f"Can't read a frame from {video_path}, nothing to display")

    # Same mask find_corners uses, placed back at its position in the full frame
    mask = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(mask, np.array([23, 50, 80]), np.array([50, 255, 255]))
    #    (round kernel, since a square one can't fill diagonal gaps at the corners)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (51, 51))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    crop_x, crop_y, _, _ = detector.CROPS[detector.video_view]
    mask_debug = np.zeros_like(frame)
    mask_debug = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)

    if predicted_corners is not None:
        for cx, cy in predicted_corners:
            cv.circle(mask_debug, (int(cx), int(cy)), 8, (255, 255, 0), -1)
    if actual_corners is not None:
        for x, y in actual_corners:
            x, y = int(round(x)), int(round(y))
            cv.circle(mask_debug, (x, y), 8, (0, 0, 255), -1)
    # Outline of the area being searched
    cv.rectangle(mask_debug, (crop_x, crop_y), (crop_x + mask.shape[1] - 1, crop_y + mask.shape[0] - 1), (0, 255, 0), 2)
    cv.namedWindow("debug", cv.WINDOW_NORMAL)
    cv.resizeWindow("debug", 800, int(800 * mask_debug.shape[0] / mask_debug.shape[1]))
    cv.imshow("debug", mask_debug)
    # Wait for a key press or the window being closed (waitKey(0) hangs if closed with the X)
    while cv.waitKey(100) == -1 and cv.getWindowProperty("debug", cv.WND_PROP_VISIBLE) >= 1:
        pass
    cv.destroyAllWindows()
    
    logger.info(f"actual: {actual_corners}")
    logger.info(f"predicted: {predicted_corners}")