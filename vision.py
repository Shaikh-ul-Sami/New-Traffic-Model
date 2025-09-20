# d:\Smart Ambulance Traffic\core\vision.py

import cv2
import threading
import numpy as np
import time  # Add this import
from ultralytics import YOLO
import constants

class VisionProcessor:
    """
    Handles video capture, frame resizing, and object detection.
    """
    def __init__(self, video_source=0, lane_name="default"):
        """Initialize the vision processor with proper resolution handling"""
        self.model = YOLO(constants.YOLO_MODEL_PATH)
        self.video_source = video_source
        self.lane_name = lane_name

        # Initialize video capture
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {video_source}")

        # Set initial capture resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, constants.MAX_INPUT_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, constants.MAX_INPUT_HEIGHT)

        # Get actual capture resolution
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Validate minimum resolution requirements
        if self.frame_width < constants.MIN_INPUT_WIDTH or self.frame_height < constants.MIN_INPUT_HEIGHT:
            raise ValueError(f"Video resolution too low: {self.frame_width}x{self.frame_height}")

        # Calculate resize dimensions maintaining aspect ratio
        self.resize_dimensions = self._calculate_resize_dimensions()
        
        print(f"[{self.lane_name}] Camera initialized:")
        print(f"  Original: {self.frame_width}x{self.frame_height}")
        print(f"  Resized: {self.resize_dimensions[0]}x{self.resize_dimensions[1]}")

        # --- Threading for Lag-Free Video ---
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

        self.resize_width = self.resize_dimensions[0]   # Add these two lines
        self.resize_height = self.resize_dimensions[1]  # to fix the reference

    def _calculate_resize_dimensions(self):
        """Calculate resize dimensions while maintaining aspect ratio"""
        aspect_ratio = self.frame_width / self.frame_height
        target_aspect = constants.RESIZE_WIDTH / constants.RESIZE_HEIGHT

        if aspect_ratio > target_aspect:
            # Width limited
            new_width = constants.RESIZE_WIDTH
            new_height = int(new_width / aspect_ratio)
        else:
            # Height limited
            new_height = constants.RESIZE_HEIGHT
            new_width = int(new_height * aspect_ratio)

        return (new_width, new_height)

    def _resize_and_pad(self, frame):
        """Resize frame and add padding to reach target dimensions"""
        # Resize while maintaining aspect ratio
        resized = cv2.resize(frame, self.resize_dimensions)

        # Create black padding
        padded = np.zeros((constants.RESIZE_HEIGHT, constants.RESIZE_WIDTH, 3), dtype=np.uint8)
        
        # Calculate padding offsets
        y_offset = (constants.RESIZE_HEIGHT - resized.shape[0]) // 2
        x_offset = (constants.RESIZE_WIDTH - resized.shape[1]) // 2
        
        # Insert resized image into padded frame
        padded[y_offset:y_offset + resized.shape[0], 
               x_offset:x_offset + resized.shape[1]] = resized
        
        return padded

    def _reader(self):
        """Reads frames from the video source in a background thread."""
        while self.running:
            success, frame = self.cap.read()
            if not success:
                # If it's a video file, it might have ended.
                if self.video_source != 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
                    continue
                else: # If it's a webcam, wait and retry
                    time.sleep(0.5)
                    continue
            
            with self.lock:
                self.latest_frame = frame
        self.cap.release()

    def read(self):
        """Returns the latest frame read by the background thread."""
        # --- FIX: Wait for the first frame to be available ---
        # This prevents other threads from getting 'None' if they ask for a frame
        # before the camera has initialized.
        for _ in range(10): # Try up to 10 times (total 1 second)
            with self.lock:
                if self.latest_frame is not None:
                    return True, self.latest_frame.copy()
            time.sleep(0.1) # Wait a moment for the reader thread
        
        # If we still don't have a frame after waiting, return failure.
        return False, None

    def process_frame(self, frame):
        """Process a frame section from 360° view"""
        try:
            # Resize frame while maintaining aspect ratio
            frame = cv2.resize(frame, (self.resize_width, self.resize_height))
            
            # Add padding if needed to reach target size
            if frame.shape[:2] != (constants.RESIZE_HEIGHT, constants.RESIZE_WIDTH):
                top = (constants.RESIZE_HEIGHT - frame.shape[0]) // 2
                bottom = constants.RESIZE_HEIGHT - frame.shape[0] - top
                left = (constants.RESIZE_WIDTH - frame.shape[1]) // 2
                right = constants.RESIZE_WIDTH - frame.shape[1] - left
                frame = cv2.copyMakeBorder(frame, top, bottom, left, right, 
                                         cv2.BORDER_CONSTANT, value=(0, 0, 0))
            
            # Run detection on the frame section
            results = self.model(frame)[0]  # Get first result
            
            # Process detections
            vehicle_count = 0
            ambulance_detected = False
            
            # Process each detection
            for det in results.boxes.data:  # Changed from xyxy to boxes.data
                class_id = int(det[5])      # Class ID is in the 6th position
                confidence = float(det[4])   # Confidence is in the 5th position
                
                if confidence > 0.5:  # Confidence threshold
                    if class_id in constants.VEHICLE_CLASSES:
                        vehicle_count += 1
                    elif class_id == constants.AMBULANCE_CLASS:
                        ambulance_detected = True
            
            # Draw annotations
            annotated_frame = results.plot()  # Changed from render() to plot()
            
            return annotated_frame, vehicle_count, ambulance_detected
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame, 0, False

    def stop(self):
        """Signals the reader thread to stop."""
        self.running = False
        self.thread.join()

class VisionSystem:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')
        self.video_source = None
        self.regions = {
            'north': [(0, 0), (640, 180)],    # Top region
            'south': [(0, 300), (640, 480)],  # Bottom region
            'east': [(440, 0), (640, 480)],   # Right region
            'west': [(0, 0), (200, 480)]      # Left region
        }

    def start_video_feed(self, video_path):
        """Initialize single video source"""
        self.video_source = cv2.VideoCapture(video_path)
        if not self.video_source.isOpened():
            raise ValueError(f"Could not open video source: {video_path}")

    def process_frame(self):
        """Process single frame and detect vehicles in all regions"""
        if self.video_source is None:
            return None

        ret, frame = self.video_source.read()
        if not ret:
            return None

        results = {}
        for region_name, coords in self.regions.items():
            # Extract region of interest
            roi = frame[coords[0][1]:coords[1][1], coords[0][0]:coords[1][0]]
            
            # Run YOLO detection
            detections = self.model(roi, conf=0.25)[0]
            
            # Count vehicles and check for ambulances
            vehicles = 0
            ambulance_detected = False
            
            for det in detections.boxes.data.tolist():
                cls = int(det[5])
                conf = float(det[4])
                
                # Class 2 is car, 5 is bus, 7 is truck
                if cls in [2, 5, 7] and conf > 0.25:
                    vehicles += 1
                # Custom class for ambulance (adjust class ID as needed)
                elif cls == 8 and conf > 0.25:  
                    ambulance_detected = True

            results[region_name] = {
                'vehicle_count': vehicles,
                'ambulance_detected': ambulance_detected
            }

        return frame, results

    def cleanup(self):
        """Release video resources"""
        if self.video_source is not None:
            self.video_source.release()