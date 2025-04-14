import cv2
import numpy as np
import mediapipe as mp
import math
import time

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Function to calculate angle between three points
def calculate_angle(a, b, c):
    a = np.array(a)  # First point
    b = np.array(b)  # Mid point
    c = np.array(c)  # End point
    
    # Calculate vectors
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    # Ensure the angle is between 0 and 180
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

# Function to create a hexagon shape for the push-up icon
def create_hexagon(center, size):
    angles = np.linspace(0, 2*np.pi, 7)[:-1]  # 6 points for hexagon
    points = []
    for angle in angles:
        x = int(center[0] + size * np.cos(angle))
        y = int(center[1] + size * np.sin(angle))
        points.append([x, y])
    return np.array(points, np.int32)

# Set up video capture
cap = cv2.VideoCapture(0)  # 0 for webcam
# For video file, use: cap = cv2.VideoCapture('path/to/video.mp4')

# Initialize variables for push-up counting
count = 0
position = None  # 'up' or 'down'
percent = 0
feedback = None
good_form = True

# Timer for the frame rate
prev_time = 0

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Failed to read from webcam or video file")
        break
    
    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    
    # Flip the image horizontally for a mirror effect
    image = cv2.flip(image, 1)
    height, width, _ = image.shape
    
    # Create blank canvas for a cleaner look matching the image example
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add the camera feed as background
    canvas = image.copy()
    
    # Convert the BGR image to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process the image with MediaPipe Pose
    results = pose.process(image_rgb)
    
    # Create a red panel on the left side (20% of width)
    red_panel = np.zeros((height, int(width * 0.2), 3), dtype=np.uint8)
    red_panel[:] = (0, 0, 255)  # BGR color format (Red)
    canvas[0:height, 0:int(width * 0.2)] = red_panel
    
    # Create a vibrant green panel on the right side (10% of width)
    green_panel = np.zeros((height, int(width * 0.1), 3), dtype=np.uint8)
    green_panel[:] = (0, 255, 0)  # BGR color format (Green)
    canvas[0:height, width-int(width * 0.1):width] = green_panel
    
    # Draw hexagon icon on the red panel (like in the image)
    hex_center = (int(width * 0.1), int(height * 0.2))
    hexagon = create_hexagon(hex_center, 40)
    cv2.polylines(canvas, [hexagon], True, (255, 255, 255), 3)
    
    # Draw "Push up" text on red panel
    cv2.putText(canvas, "Push up", (20, 150), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Draw percentage on green panel
    cv2.putText(canvas, f"{int(percent)} %", (width-int(width * 0.09), height // 2), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Draw "Nice One" text in bright green at top right when form is good
    if good_form:
        cv2.putText(canvas, "Nice One", (width-int(width * 0.28), 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    if results.pose_landmarks:
        # Extract landmarks of interest
        landmarks = results.pose_landmarks.landmark
        
        # Get coordinates for key points - using the same side as in the example image
        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * width,
                   landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * height]
        elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * width,
                landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * height]
        wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * width,
                landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * height]
        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x * width,
              landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y * height]
        knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x * width,
               landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y * height]
        ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x * width,
                landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y * height]
        
        # Calculate angles
        shoulder_angle = calculate_angle(hip, shoulder, elbow)
        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        hip_angle = calculate_angle(shoulder, hip, knee)
        knee_angle = calculate_angle(hip, knee, ankle)
        
        # Draw magenta circles at key landmarks (similar to image)
        for point in [shoulder, elbow, wrist, hip, knee, ankle]:
            cv2.circle(canvas, (int(point[0]), int(point[1])), 12, (255, 0, 255), -1)  # Magenta circles
        
        # Draw white connecting lines between points
        cv2.line(canvas, (int(shoulder[0]), int(shoulder[1])), 
                 (int(elbow[0]), int(elbow[1])), (255, 255, 255), 2)
        cv2.line(canvas, (int(elbow[0]), int(elbow[1])), 
                 (int(wrist[0]), int(wrist[1])), (255, 255, 255), 2)
        cv2.line(canvas, (int(shoulder[0]), int(shoulder[1])), 
                 (int(hip[0]), int(hip[1])), (255, 255, 255), 2)
        cv2.line(canvas, (int(hip[0]), int(hip[1])), 
                 (int(knee[0]), int(knee[1])), (255, 255, 255), 2)
        cv2.line(canvas, (int(knee[0]), int(knee[1])), 
                 (int(ankle[0]), int(ankle[1])), (255, 255, 255), 2)
        
        # Display hip angle (matching the image)
        cv2.putText(canvas, f"{int(hip_angle)} degrees", (int(hip[0]) - 60, int(hip[1]) + 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Display shoulder angle 
        cv2.putText(canvas, f"{int(shoulder_angle)} degrees", (int(shoulder[0]) - 60, int(shoulder[1]) + 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Check form quality
        good_form = True
        
        # Push-up form analysis using angles
        if 160 <= hip_angle <= 180 and 150 <= shoulder_angle <= 180:
            # Push-up position detected
            if elbow_angle > 150:  # Up position
                position = "up"
                percent = 100
                feedback = "Good position"
            elif elbow_angle < 90:  # Down position
                position = "down"
                percent = 0
                if position == "up":  # If previously in up position, count a push-up
                    count += 1
                feedback = "Push up"
            else:  # In between
                percent = (elbow_angle - 90) * (100 / 60)  # Scale between 0-100%
                feedback = "Halfway"
                
            # Check if back is straight
            if hip_angle < 160:
                feedback = "Attention! Not perfect Long Line Body"
                good_form = False
        
        # Draw push-up count on panel
        cv2.putText(canvas, f"Count: {count}", (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw form feedback centered at top (matching the image)
        if feedback and not good_form:
            # Draw the warning text in red
            cv2.putText(canvas, "Attention! Not perfect Long Line Body", (width//2 - 300, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    
    # Draw performance meter on right side green panel (vertical bar)
    bar_height = int(height * percent / 100)
    cv2.rectangle(canvas, (width-int(width * 0.1), height - bar_height), 
                  (width, height), (0, 255, 0), -1)
    
    # Add "100 %" at the bottom of the green bar
    cv2.putText(canvas, "100 %", (width-int(width * 0.09), height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Display the resulting image
    cv2.imshow('Push-up Form Analysis', canvas)
    
    # Break the loop if 'q' is pressed
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()