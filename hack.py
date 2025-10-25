import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import deque

# --- OPTIMIZED CONFIGURATION ---
CONFIG = {
    # Smoothing parameters (optimized for accuracy)
    'SMOOTHING_ALPHA': 0.75,  # Increased for more responsive tracking
    'HISTORY_SIZE': 3,  # Reduced for speed
    'OUTLIER_THRESHOLD': 1.8,  # Tighter for better accuracy
    
    # Chair expansion parameters
    'MIN_SCALE': 1.5,
    'MAX_SCALE': 3.5,
    'DEFAULT_SCALE': 1.8,
    
    # Pose detection thresholds - OPTIMIZED FOR ACCURACY
    'ASPECT_RATIO_SITTING': 1.25,
    'ASPECT_RATIO_STANDING': 1.65,
    'ASPECT_RATIO_STRETCHING': 1.95,
    
    # Pose stability - prevents flickering
    'POSE_CHANGE_THRESHOLD': 0.08,  # Hysteresis for pose changes
    'POSE_CONFIRMATION_FRAMES': 2,  # Frames needed to confirm pose change
    
    # Movement detection
    'MOVEMENT_THRESHOLD': 25,
    'FAST_MOVEMENT_ALPHA': 0.5,
    
    # ID tracking parameters
    'MAX_ID_DISTANCE': 180,  # Max distance for ID reassignment
    'ID_MEMORY_FRAMES': 30,
    
    # Pairing parameters
    'MAX_PAIR_DIST': 150,
    'MEMORY_FRAMES': 30,
    
    # Visual parameters
    'PERSON_THICKNESS': 2,
    'CHAIR_THICKNESS': 5,
    'SHOW_DEBUG': True,
    'CALIBRATION_MODE': True,
    
    # Performance optimization
    'FRAME_WIDTH': 1280,
    'FRAME_HEIGHT': 720,
    'SKIP_FRAMES': 0,  # Process every frame for accuracy
}

# --- COLORS ---
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), 
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (0, 165, 255), (128, 0, 128), (255, 128, 0), (0, 128, 255)
]


# --- OPTIMIZED TRACKING CLASS ---
class PersonTracker:
    """Optimized person tracker with improved accuracy"""
    
    __slots__ = ['person_id', 'box_history', 'smoothed_box', 'movement_history',
                 'last_scale_factor', 'frames_since_seen', 'last_center',
                 'current_aspect_ratio', 'current_pose', 'pose_color',
                 'avg_movement', 'pose_confirmation_count', 'pending_pose']
    
    def __init__(self, person_id):
        self.person_id = person_id
        self.box_history = deque(maxlen=CONFIG['HISTORY_SIZE'])
        self.smoothed_box = None
        self.movement_history = deque(maxlen=3)
        self.last_scale_factor = CONFIG['DEFAULT_SCALE']
        self.frames_since_seen = 0
        self.last_center = None
        
        # Cached values for performance
        self.current_aspect_ratio = 1.0
        self.current_pose = 'sitting'
        self.pose_color = (0, 255, 0)
        self.avg_movement = 0
        
        # Pose stability
        self.pose_confirmation_count = 0
        self.pending_pose = None
        
    def update(self, new_box):
        """Update tracker with new detection (optimized)"""
        self.frames_since_seen = 0
        
        # Fast outlier rejection
        if self.smoothed_box is not None:
            if self._is_outlier_fast(new_box):
                return self.smoothed_box
        
        # Add to history
        self.box_history.append(new_box)
        
        # Calculate movement (vectorized)
        new_center = ((new_box[0] + new_box[2]) * 0.5, (new_box[1] + new_box[3]) * 0.5)
        if self.last_center is not None:
            dx = new_center[0] - self.last_center[0]
            dy = new_center[1] - self.last_center[1]
            movement = (dx*dx + dy*dy) ** 0.5
            self.movement_history.append(movement)
            # Update cached average
            self.avg_movement = sum(self.movement_history) / len(self.movement_history)
        self.last_center = new_center
        
        # Adaptive smoothing
        if self.smoothed_box is None:
            self.smoothed_box = new_box
        else:
            alpha = CONFIG['FAST_MOVEMENT_ALPHA'] if self.avg_movement > CONFIG['MOVEMENT_THRESHOLD'] else CONFIG['SMOOTHING_ALPHA']
            self.smoothed_box = tuple(alpha * new_box[i] + (1 - alpha) * self.smoothed_box[i] for i in range(4))
        
        # Update pose with stability check
        self._update_pose_stable()
        
        return self.smoothed_box
    
    def _is_outlier_fast(self, new_box):
        """Fast outlier detection (optimized)"""
        prev = self.smoothed_box
        
        # Calculate ratios in one pass
        w_ratio = (new_box[2] - new_box[0]) / (prev[2] - prev[0])
        h_ratio = (new_box[3] - new_box[1]) / (prev[3] - prev[1])
        
        threshold = CONFIG['OUTLIER_THRESHOLD']
        inv_threshold = 1.0 / threshold
        
        return (w_ratio > threshold or w_ratio < inv_threshold or 
                h_ratio > threshold or h_ratio < inv_threshold)
    
    def _update_pose_stable(self):
        """Update pose with stability check to prevent flickering"""
        if self.smoothed_box is None:
            return
        
        # Calculate aspect ratio
        width = self.smoothed_box[2] - self.smoothed_box[0]
        height = self.smoothed_box[3] - self.smoothed_box[1]
        new_aspect_ratio = height / width if width > 0 else 1.0
        
        # Determine new pose
        if new_aspect_ratio >= CONFIG['ASPECT_RATIO_STRETCHING']:
            new_pose = 'stretching'
            new_color = (0, 255, 255)
        elif new_aspect_ratio >= CONFIG['ASPECT_RATIO_STANDING']:
            new_pose = 'standing'
            new_color = (255, 165, 0)
        else:
            new_pose = 'sitting'
            new_color = (0, 255, 0)
        
        # Pose stability logic - prevent rapid flickering
        if new_pose != self.current_pose:
            # Check if aspect ratio change is significant
            aspect_change = abs(new_aspect_ratio - self.current_aspect_ratio)
            
            if aspect_change >= CONFIG['POSE_CHANGE_THRESHOLD']:
                if self.pending_pose == new_pose:
                    self.pose_confirmation_count += 1
                    if self.pose_confirmation_count >= CONFIG['POSE_CONFIRMATION_FRAMES']:
                        # Confirm pose change
                        self.current_pose = new_pose
                        self.pose_color = new_color
                        self.current_aspect_ratio = new_aspect_ratio
                        self.pose_confirmation_count = 0
                        self.pending_pose = None
                else:
                    # New pending pose
                    self.pending_pose = new_pose
                    self.pose_confirmation_count = 1
            else:
                # Change too small, keep current pose
                self.pose_confirmation_count = 0
                self.pending_pose = None
        else:
            # Same pose, update aspect ratio smoothly
            self.current_aspect_ratio = 0.7 * new_aspect_ratio + 0.3 * self.current_aspect_ratio
            self.pose_confirmation_count = 0
            self.pending_pose = None
    
    def get_box_dimensions(self):
        """Get width and height of box"""
        if self.smoothed_box is None:
            return 0, 0
        return (self.smoothed_box[2] - self.smoothed_box[0], 
                self.smoothed_box[3] - self.smoothed_box[1])
    
    def get_pose_state(self):
        """Return cached pose state (O(1) operation)"""
        return self.current_pose, self.pose_color
    
    def get_adaptive_scale_factor(self):
        """Get adaptive chair scale based on pose (optimized)"""
        if self.current_pose == 'stretching':
            scale = 2.5 + (self.current_aspect_ratio - CONFIG['ASPECT_RATIO_STRETCHING']) * 0.8
        elif self.current_pose == 'standing':
            scale = 2.0 + (self.current_aspect_ratio - CONFIG['ASPECT_RATIO_STANDING']) * 0.5
        else:
            scale = CONFIG['DEFAULT_SCALE']
        
        # Clamp and smooth
        scale = max(CONFIG['MIN_SCALE'], min(CONFIG['MAX_SCALE'], scale))
        self.last_scale_factor = 0.7 * scale + 0.3 * self.last_scale_factor
        
        return self.last_scale_factor


# --- GLOBAL TRACKING ---
person_trackers = {}
person_color_map = {}
next_stable_id = 1
yolo_id_to_stable_id = {}


# --- OPTIMIZED HELPER FUNCTIONS ---
def get_box_center(box):
    """Get center of bounding box (inline optimized)"""
    return int((box[0] + box[2]) * 0.5), int((box[1] + box[3]) * 0.5)


def min_box_distance_fast(box1, box2):
    """Fast minimum edge-to-edge distance (optimized)"""
    # Check overlap first
    if not (box1[2] < box2[0] or box2[2] < box1[0] or box1[3] < box2[1] or box2[3] < box1[1]):
        return 0
    
    h_dist = max(0, box2[0] - box1[2], box1[0] - box2[2])
    v_dist = max(0, box2[1] - box1[3], box1[1] - box2[3])
    
    return (h_dist * h_dist + v_dist * v_dist) ** 0.5


def expand_box(box, scale_factor):
    """Expand box from its center by scale factor"""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = (x2 - x1) * scale_factor * 0.5
    h = (y2 - y1) * scale_factor * 0.5
    
    return (cx - w, cy - h, cx + w, cy + h)


def ensure_person_inside_chair(person_box, chair_box):
    """Ensure chair box contains person box"""
    px1, py1, px2, py2 = person_box
    cx1, cy1, cx2, cy2 = chair_box
    
    if px1 >= cx1 and py1 >= cy1 and px2 <= cx2 and py2 <= cy2:
        return chair_box
    
    padding = 20
    return (min(cx1, px1 - padding), min(cy1, py1 - padding),
            max(cx2, px2 + padding), max(cy2, py2 + padding))


def find_closest_chair(person_box, chairs, claimed_chairs):
    """Find closest unclaimed chair to person (vectorized)"""
    if not chairs:
        return None, float('inf')
    
    closest_chair = None
    min_dist = float('inf')
    
    for chair_box, chair_id in chairs:
        if chair_id in claimed_chairs:
            continue
        
        dist = min_box_distance_fast(person_box, chair_box)
        
        if dist < min_dist:
            min_dist = dist
            closest_chair = (chair_box, chair_id)
    
    return closest_chair, min_dist


def get_stable_person_id(yolo_id, person_box, current_yolo_ids):
    """
    Improved ID tracking with spatial and temporal consistency
    """
    global next_stable_id, yolo_id_to_stable_id, person_trackers
    
    # Known YOLO ID - return stable ID
    if yolo_id in yolo_id_to_stable_id:
        return yolo_id_to_stable_id[yolo_id]
    
    # New YOLO ID - check for nearby lost trackers
    person_center = get_box_center(person_box)
    person_center_arr = np.array(person_center)
    
    # Find lost trackers
    lost_trackers = []
    for stable_id, tracker in person_trackers.items():
        # Check if this stable ID is not currently active
        active = any(sid == stable_id for sid in yolo_id_to_stable_id.values())
        
        if not active and tracker.frames_since_seen <= 5 and tracker.last_center is not None:
            lost_trackers.append((stable_id, tracker))
    
    # Find closest lost tracker
    if lost_trackers:
        distances = [(stable_id, np.linalg.norm(person_center_arr - np.array(tracker.last_center))) 
                     for stable_id, tracker in lost_trackers]
        
        closest_id, closest_dist = min(distances, key=lambda x: x[1])
        
        if closest_dist < CONFIG['MAX_ID_DISTANCE']:
            yolo_id_to_stable_id[yolo_id] = closest_id
            print(f"  [ID Reassignment] YOLO ID {int(yolo_id)} → Person {int(closest_id)} (Δ={closest_dist:.0f}px)")
            return closest_id
    
    # New person
    stable_id = next_stable_id
    next_stable_id += 1
    yolo_id_to_stable_id[yolo_id] = stable_id
    
    return stable_id


def draw_calibration_panel(frame, trackers):
    """Optimized calibration panel with better layout"""
    if not CONFIG['CALIBRATION_MODE'] or not trackers:
        return
    
    panel_x, panel_y = 10, 100
    line_h = 24
    
    # Calculate panel size
    num_people = len(trackers)
    panel_h = num_people * line_h * 4 + 50
    
    # Draw semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x - 5, panel_y - 5), 
                 (panel_x + 380, panel_y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Header
    cv2.putText(frame, "=== TRACKING STATUS ===", (panel_x, panel_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    y = panel_y + 30
    
    for person_id, tracker in trackers.items():
        width, height = tracker.get_box_dimensions()
        pose_state, pose_color = tracker.get_pose_state()
        
        # Person ID
        cv2.putText(frame, f"Person {int(person_id)}:", (panel_x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        y += line_h
        
        # Dimensions
        cv2.putText(frame, f"  Box: {int(width)}x{int(height)}px", (panel_x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y += line_h
        
        # Pose with background highlight
        pose_text = f"  Pose: {pose_state.upper()}"
        if pose_state != 'sitting':
            text_size = cv2.getTextSize(pose_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(frame, (panel_x - 2, y - text_size[1] - 2),
                         (panel_x + text_size[0] + 2, y + 2), (0, 0, 255), -1)
            text_color = (255, 255, 255)
            font_weight = 2
        else:
            text_color = pose_color
            font_weight = 1
        cv2.putText(frame, pose_text, (panel_x, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, font_weight)
        y += line_h
        
        # Movement with color coding
        movement_color = (0, 0, 255) if pose_state != 'sitting' else (0, 255, 0)
        cv2.putText(frame, f"  Movement: {tracker.avg_movement:.1f} px/f",
                   (panel_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, movement_color, 1)
        y += line_h + 8


def draw_debug_info(frame, person_box, chair_box, color):
    """Lightweight debug visualization"""
    if not CONFIG['SHOW_DEBUG']:
        return
    
    person_center = get_box_center(person_box)
    chair_center = get_box_center(chair_box)
    
    cv2.circle(frame, person_center, 4, (0, 255, 0), -1)
    cv2.circle(frame, chair_center, 4, (255, 0, 0), -1)
    cv2.line(frame, person_center, chair_center, color, 1)


# --- MAIN DETECTION FUNCTION ---
def main():
    global person_trackers, person_color_map, yolo_id_to_stable_id
    
    # Initialize model
    model = YOLO('yolov8n.pt')
    
    # Open camera
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG['FRAME_WIDTH'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG['FRAME_HEIGHT'])
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return
    
    print("=" * 70)
    print("OPTIMIZED PERSON-CHAIR DETECTION SYSTEM")
    print("=" * 70)
    print("Features:")
    print("  ✓ Stable ID tracking across pose changes")
    print("  ✓ Accurate pose detection (sitting/standing/stretching)")
    print("  ✓ Real-time movement tracking")
    print("  ✓ Visual alerts for standing/stretching")
    print("\nControls:")
    print("  'q' - Quit")
    print("  'c' - Toggle calibration panel")
    print("  'd' - Toggle debug mode")
    print("=" * 70)
    
    frame_count = 0
    fps_list = deque(maxlen=30)
    last_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # YOLO tracking
        results = model.track(
            frame,
            persist=True,
            classes=[0, 56],
            tracker="bytetrack.yaml",
            verbose=False,
            conf=0.5,  # Confidence threshold
            iou=0.5    # IoU threshold for NMS
        )
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy()
            
            people = []
            chairs = []
            
            # Separate people and chairs
            for i in range(len(boxes)):
                box = tuple(boxes[i])
                cls_id = classes[i]
                track_id = track_ids[i]
                
                if cls_id == 0:
                    people.append((box, track_id))
                elif cls_id == 56:
                    chairs.append((box, track_id))
            
            current_person_ids = set()
            claimed_chairs = set()
            current_yolo_ids = set(track_ids[classes == 0])
            
            # Process each person
            for person_box, yolo_id in people:
                # Get stable ID
                person_id = get_stable_person_id(yolo_id, person_box, current_yolo_ids)
                current_person_ids.add(person_id)
                
                # Initialize tracker if new
                if person_id not in person_trackers:
                    person_trackers[person_id] = PersonTracker(person_id)
                    person_color_map[person_id] = COLORS[len(person_color_map) % len(COLORS)]
                    print(f"\n>>> New Person {int(person_id)} detected")
                
                tracker = person_trackers[person_id]
                smoothed_box = tracker.update(person_box)
                color = person_color_map[person_id]
                
                # Find closest chair
                chair_info, dist = find_closest_chair(smoothed_box, chairs, claimed_chairs)
                
                if chair_info is not None and dist < CONFIG['MAX_PAIR_DIST']:
                    chair_box, chair_id = chair_info
                    claimed_chairs.add(chair_id)
                    
                    # Expand chair box
                    scale_factor = tracker.get_adaptive_scale_factor()
                    enlarged_chair = expand_box(chair_box, scale_factor)
                    enlarged_chair = ensure_person_inside_chair(smoothed_box, enlarged_chair)
                    
                    # Draw chair
                    cx1, cy1, cx2, cy2 = map(int, enlarged_chair)
                    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, CONFIG['CHAIR_THICKNESS'])
                    
                    pose_state, pose_color = tracker.get_pose_state()
                    alert = "⚠️ " if pose_state != 'sitting' else ""
                    chair_label = f"{alert}Chair {int(person_id)} [{pose_state.upper()}]"
                    cv2.putText(frame, chair_label, (cx1, cy1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, pose_color, 2)
                    
                    # Draw person
                    px1, py1, px2, py2 = map(int, smoothed_box)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), color, CONFIG['PERSON_THICKNESS'])
                    cv2.putText(frame, f"P{int(person_id)}", (px1, py1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    draw_debug_info(frame, smoothed_box, chair_box, color)
                    
                    # Console output every 30 frames
                    if frame_count % 30 == 0:
                        status = "⚠️ ALERT" if pose_state != 'sitting' else "✓ OK"
                        print(f"P{int(person_id)}: {pose_state.upper()} | {tracker.avg_movement:.1f}px/f [{status}]")
                
                else:
                    # Person without chair
                    px1, py1, px2, py2 = map(int, smoothed_box)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), color, CONFIG['PERSON_THICKNESS'])
                    
                    pose_state, pose_color = tracker.get_pose_state()
                    alert = "⚠️" if pose_state != 'sitting' else ""
                    cv2.putText(frame, f"{alert}P{int(person_id)} [{pose_state.upper()}]",
                               (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, pose_color, 2)
            
            # Cleanup old trackers
            for person_id in list(person_trackers.keys()):
                if person_id not in current_person_ids:
                    person_trackers[person_id].frames_since_seen += 1
                    if person_trackers[person_id].frames_since_seen > CONFIG['MEMORY_FRAMES']:
                        del person_trackers[person_id]
                        print(f"\n>>> Person {int(person_id)} removed")
            
            # Cleanup old YOLO mappings
            for yolo_id in list(yolo_id_to_stable_id.keys()):
                if yolo_id not in current_yolo_ids:
                    stable_id = yolo_id_to_stable_id[yolo_id]
                    if stable_id not in person_trackers:
                        del yolo_id_to_stable_id[yolo_id]
            
            # Draw unclaimed chairs
            for chair_box, chair_id in chairs:
                if chair_id not in claimed_chairs:
                    cx1, cy1, cx2, cy2 = map(int, chair_box)
                    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (128, 128, 128), 1)
        
        # Draw calibration panel
        draw_calibration_panel(frame, person_trackers)
        
        # FPS counter
        current_time = time.time()
        fps = 1.0 / (current_time - last_time) if (current_time - last_time) > 0 else 0
        last_time = current_time
        fps_list.append(fps)
        avg_fps = sum(fps_list) / len(fps_list)
        
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Optimized Person-Chair Detection", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            CONFIG['CALIBRATION_MODE'] = not CONFIG['CALIBRATION_MODE']
            print(f"\nCalibration mode: {'ON' if CONFIG['CALIBRATION_MODE'] else 'OFF'}")
        elif key == ord('d'):
            CONFIG['SHOW_DEBUG'] = not CONFIG['SHOW_DEBUG']
            print(f"Debug mode: {'ON' if CONFIG['SHOW_DEBUG'] else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n\nSession complete. Average FPS: {avg_fps:.1f}")
    print(f"Total frames processed: {frame_count}")


if __name__ == "__main__":
    main()