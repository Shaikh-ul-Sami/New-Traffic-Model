# ===================================================================
# ALL IMPORTS
# ===================================================================
import os
import sys
import cv2
import threading
import time

# Add the project root to the Python path to allow for absolute imports
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from audio import audio_listener_thread
from vision import VisionProcessor  # <- Add this specific import
from traffic_system import TrafficSystem
import constants

# Conditionally import Pygame for graceful error handling if it's not installed
try:
    import pygame
    from Simulation.traffic_gui import TrafficLight, BLACK, WHITE
except ImportError:
    print("Warning: Pygame or traffic_gui.py not found. GUI simulation cannot run.")
    pygame = None
    TrafficLight = None

# ===================================================================
# SHARED STATE & APPLICATION SETUP
# ===================================================================
state_lock = threading.Lock()
traffic_system = TrafficSystem()
last_frames = {lane: None for lane in constants.LANES}
stop_event = threading.Event()

def select_video_sources_cli():
    """A command-line fallback for selecting video files."""
    selected_sources = {}
    print("\n--- GUI Dialog Failed. Using Command-Line Input ---")
    print("Please enter the full path for each video file below.")
    print("(You can drag and drop the file into the terminal window)\n")

    for lane in constants.LANES:
        while True:
            filepath = input(f"Enter path for {lane.upper()} lane: ").strip().strip('"')
            if os.path.exists(filepath):
                selected_sources[lane] = filepath
                print(f"  ✅ {lane.title()} Lane: {os.path.basename(filepath)}")
                break
            else:
                print(f"  ❌ ERROR: File not found at '{filepath}'. Please try again.")
    return selected_sources

def select_video_sources():
    """Opens file dialogs for the user to select a video for each lane."""
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()

        selected_sources = {}
        print("\n--- Please Select Video Files for Each Lane ---")
        for lane in constants.LANES:
            filepath = filedialog.askopenfilename(
                title=f"Select video for {lane.upper()} lane",
                filetypes=[("Video Files", ".mp4 *.avi *.mov *.mkv"), ("All Files", ".*")]
            )
            if not filepath:
                print(f"❌ Canceled selection for {lane} lane. Exiting application.")
                return None
            selected_sources[lane] = filepath
            print(f"  ✅ {lane.title()} Lane: {os.path.basename(filepath)}")
        root.destroy()
        return selected_sources
    except Exception as e:
        print(f"Warning: Could not open GUI file dialog ({e}).")
        return select_video_sources_cli()

def select_video_source():
    """Opens file dialog for selecting the 360° camera feed"""
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()

        print("\n--- Please Select 360° Camera Video Feed ---")
        filepath = filedialog.askopenfilename(
            title="Select 360° camera video feed",
            filetypes=[("Video Files", ".mp4 *.avi *.mov *.mkv"), ("All Files", ".*")]
        )
        if not filepath:
            print("❌ Canceled video selection. Exiting application.")
            return None
        print(f"✅ Selected: {os.path.basename(filepath)}")
        return filepath
    except Exception as e:
        print(f"Warning: Could not open GUI file dialog ({e}).")
        return input("Enter path for 360° camera feed: ").strip().strip('"')

def pre_flight_checks(video_sources):
    """Checks for essential files before starting the application."""
    print("--- Running Pre-flight Checks ---")
    if not os.path.exists(constants.YOLO_MODEL_PATH):
        print(f"❌ ERROR: YOLO model file not found at '{constants.YOLO_MODEL_PATH}'")
        return False
    for lane, source in video_sources.items():
        if not str(source).isdigit() and not os.path.exists(source):
            print(f"❌ ERROR: Video file for lane '{lane}' not found at '{source}'")
            return False
    print("✅ All checks passed.")
    return True

def handle_input():
    """Processes Pygame events, like closing the window."""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False
    return True

def system_logic_thread():
    """Dedicated thread to run the main traffic system logic"""
    print("⚙ System logic thread started.")
    while not stop_event.is_set():
        with state_lock:
            active_lane = traffic_system.update_traffic_state()
            # Update traffic lights based on active lane
            for lane, light in traffic_lights.items():
                if lane == active_lane:
                    light.set_green()
                else:
                    light.set_red()
        time.sleep(0.1)
    print("System logic thread stopped.")

# ===================================================================
# FIXED VIDEO PROCESSING THREAD
# ===================================================================
def video_processing_thread(lane, video_source):
    """Background thread for video capture, detection, and state updates for a single lane."""
    global last_frames
    try:
        # The VisionProcessor handles its own background reading thread.
        vision_processor = VisionProcessor(video_source=video_source, lane_name=lane)
    except IOError as e:
        print(f"---!!! ERROR !!!--- Could not start video processing for {lane}: {e}")
        return

    # --- Playback Speed & Timing ---
    video_fps = vision_processor.cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0:
        video_fps = 30  # Fallback for webcams or problematic files
    
    PLAYBACK_SPEED_MULTIPLIER = 3.0 # Let's play the video 3x faster for the simulation
    frame_duration = 1 / (video_fps * PLAYBACK_SPEED_MULTIPLIER)
    frame_count = 0

    print(f"▶ Starting video thread for {lane} | Source FPS: {video_fps:.1f}, Target Playback: {PLAYBACK_SPEED_MULTIPLIER}x")

    while not stop_event.is_set():
        start_time = time.time()

        # The VisionProcessor's read() method gets the latest frame from its internal buffer.
        success, frame = vision_processor.read()

        # --- RELIABLE VIDEO LOOPING ---
        # If read() fails, it means the video file has ended. We loop it.
        # This is more reliable than checking frame counts.
        if not success or frame is None:
            # For video files, this means the video has ended. For webcams, it's a signal loss.
            if not isinstance(video_source, int):
                print(f"ℹ Video finished for lane '{lane}'. Thread will stop.")
                break # Exit the loop to stop the thread
            else:
                print(f"---! WARNING !--- Signal lost for webcam on lane '{lane}'.")
                break # Stop the thread if a webcam fails

        # --- FRAME PROCESSING ---
        if frame_count % constants.PROCESS_EVERY_NTH_FRAME == 0:
            annotated_frame, vehicle_count, ambulance_detected = vision_processor.process_frame()
            with state_lock:
                traffic_system.update_detection_results(lane, vehicle_count, ambulance_detected)
        else:
            # If not doing full processing, just resize the raw frame for display.
            annotated_frame = cv2.resize(frame, (constants.RESIZE_WIDTH, vision_processor.new_height))

        with state_lock:
            display_frame = traffic_system.draw_lights_on_frame(annotated_frame, lane)
            if display_frame is not None:
                last_frames[lane] = display_frame.copy()

        frame_count += 1

        # Maintain playback timing to achieve the desired speed multiplier.
        elapsed_time = time.time() - start_time
        sleep_time = max(0, frame_duration - elapsed_time)
        time.sleep(sleep_time)

    vision_processor.stop()
    print(f"🛑 Video processing thread for {lane} stopped.")

# ===================================================================
# PROCESS 360 VIDEO
# ===================================================================
def process_360_frame(frame):
    """Process the 360° frame by dividing it into four quadrants"""
    height, width = frame.shape[:2]
    
    # Divide frame into quadrants for each lane
    lanes = {
        'north': frame[0:height//2, width//4:3*width//4],
        'south': frame[height//2:height, width//4:3*width//4],
        'east': frame[height//4:3*height//4, width//2:width],
        'west': frame[height//4:3*height//4, 0:width//2]
    }
    
    return lanes

def video_processing_thread(video_source):
    """Process 360° video feed"""
    try:
        vision_processor = VisionProcessor(video_source=video_source)
        
        while not stop_event.is_set():
            success, frame = vision_processor.read()
            if not success:
                print("Failed to read from 360° camera")
                break
                
            # Split frame into lanes
            lane_frames = process_360_frame(frame)
            
            # Process each lane section
            for lane, lane_frame in lane_frames.items():
                annotated_frame, vehicle_count, ambulance_detected = vision_processor.process_frame(lane_frame)
                
                with state_lock:
                    traffic_system.update_detection_results(lane, vehicle_count, ambulance_detected)
                    last_frames[lane] = annotated_frame
                    
            time.sleep(0.03)  # ~30 FPS
    except Exception as e:
        print(f"Error in video processing thread: {e}")
    finally:
        vision_processor.stop()
        print("Video processing thread stopped")

# ===================================================================
# DRAWING SCREEN
# ===================================================================
def draw_screen(screen, traffic_lights, fonts, clock):
    """Draws all elements onto the screen."""
    screen.fill(BLACK)
    
    positions = {
        'north': (0, 0),
        'south': (constants.RESIZE_WIDTH, 0),
        'east': (0, 360),
        'west': (constants.RESIZE_WIDTH, 360)
    }

    with state_lock:
        for lane, frame in last_frames.items():
            if frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pygame = pygame.image.frombuffer(frame_rgb.tobytes(), frame.shape[1::-1], "RGB")
                screen.blit(frame_pygame, positions[lane])

    with state_lock:
        for name, light in traffic_lights.items():
            state = traffic_system.light_states[name].lower()
            light.set_light(state)
            light.draw(screen)
            label_text = fonts['small'].render(name.upper(), True, WHITE)
            label_pos = label_text.get_rect(center=(light.x, light.y - 40))
            screen.blit(label_text, label_pos)

        status_y = 20
        for lane, count in traffic_system.density_per_lane.items():
            vehicle_text = fonts['normal'].render(f"{lane.title()} Vehicles: {count}", True, WHITE)
            screen.blit(vehicle_text, (constants.RESIZE_WIDTH * 2 + 10, status_y))
            status_y += 30
        
        status_y += 10
        reason = "Normal Operation"
        if traffic_system.siren_heard: reason = "Siren Detected"
        elif traffic_system.density_alert_sent: reason = "High Density"
        reason_text = fonts['normal'].render(f"Reason: {reason}", True, WHITE)
        screen.blit(reason_text, (constants.RESIZE_WIDTH * 2 + 10, status_y))

    fps_text = fonts['normal'].render(f"FPS: {clock.get_fps():.1f}", True, WHITE)
    screen.blit(fps_text, (constants.RESIZE_WIDTH * 2 + 10, status_y + 40))
        
    pygame.display.flip()

# ===================================================================
# MAIN
# ===================================================================
def main():
    # Initialize thread list and pygame
    processing_threads = []
    pygame.init()
    
    try:
        # Set up display window
        screen_width = constants.RESIZE_WIDTH * 2 + 400  # Extra space for stats
        screen_height = constants.RESIZE_HEIGHT * 2
        screen = pygame.display.set_mode((screen_width, screen_height))
        pygame.display.set_caption("Smart Traffic System")
        
        # Initialize fonts
        fonts = {
            'normal': pygame.font.Font(None, 36),
            'small': pygame.font.Font(None, 24)
        }
        
        # Initialize clock for FPS control
        clock = pygame.time.Clock()
        
        # Initialize traffic lights
        traffic_lights = {}
        light_positions = {
            'north': (constants.RESIZE_WIDTH // 2, 20),
            'south': (constants.RESIZE_WIDTH * 3 // 2, 20),
            'east': (constants.RESIZE_WIDTH // 2, constants.RESIZE_HEIGHT + 20),
            'west': (constants.RESIZE_WIDTH * 3 // 2, constants.RESIZE_HEIGHT + 20)
        }
        
        for lane, pos in light_positions.items():
            traffic_lights[lane] = TrafficLight(pos[0], pos[1])

        # Select and validate video source
        video_source = select_video_source()
        if not video_source:
            sys.exit(1)

        if not pre_flight_checks({'360_cam': video_source}):
            sys.exit(1)

        # Create and start video processing thread
        vision_thread = threading.Thread(
            target=video_processing_thread,
            args=(video_source,)
        )
        vision_thread.start()
        processing_threads.append(vision_thread)

        # Start audio listener thread with callback
        def siren_callback(is_detected):
            with state_lock:
                traffic_system.siren_heard = is_detected
        
        audio_thread = threading.Thread(
            target=audio_listener_thread,
            args=(siren_callback,)
        )
        audio_thread.start()
        processing_threads.append(audio_thread)

        # Main loop
        while not stop_event.is_set():
            if not handle_input():  # Check for quit events
                break
                
            # Draw everything
            draw_screen(screen, traffic_lights, fonts, clock)
            
            # Cap at 30 FPS
            clock.tick(30)

    except KeyboardInterrupt:
        print("\nShutdown signal received. Waiting for threads to finish...")
    
    finally:
        stop_event.set()
        pygame.quit()
        
        # Wait for all threads to finish
        for thread in processing_threads:
            thread.join()
        
        print("All threads stopped. Exiting...")

if __name__ == "__main__":
    main()