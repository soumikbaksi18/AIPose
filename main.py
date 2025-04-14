import cv2
import numpy as np
import mediapipe as mp
import math
import time
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import json
import asyncio
import threading

# Initialize FastAPI
app = FastAPI(title="Exercise Tracker API")

# Initialize exercise counters and state
exercise_stats = {
    "bicep_curl": {"count": 0, "stage": None},
    "pushup": {"count": 0, "stage": None}
}

# Current exercise selection
current_exercise = "bicep_curl"

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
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

# For WebSocket connections
connected_clients = []

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            # Receive and process any messages from client
            data = await websocket.receive_text()
            data = json.loads(data)
            
            # Handle exercise selection messages
            if "exercise" in data:
                global current_exercise
                current_exercise = data["exercise"]
                print(f"Changed exercise to: {current_exercise}")
            
            # Send current stats
            await websocket.send_json(exercise_stats)
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        connected_clients.remove(websocket)

# Function to broadcast stats to all connected clients
async def broadcast_stats():
    if connected_clients:
        for client in connected_clients:
            try:
                await client.send_json(exercise_stats)
            except Exception as e:
                print(f"Error broadcasting to client: {e}")

# Simple HTML page for the frontend
@app.get("/", response_class=HTMLResponse)
async def get():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Exercise Tracker</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 800px; margin: 0 auto; }
            .counter { font-size: 72px; margin: 20px 0; }
            .exercise-btn { 
                padding: 15px 25px;
                font-size: 18px;
                margin: 10px;
                cursor: pointer;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
            }
            .active { background-color: #2E7D32; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Exercise Counter</h1>
            
            <div>
                <button id="bicepBtn" class="exercise-btn active" onclick="selectExercise('bicep_curl')">Bicep Curl</button>
                <button id="pushupBtn" class="exercise-btn" onclick="selectExercise('pushup')">Pushup</button>
            </div>
            
            <h2 id="currentExercise">Current Exercise: Bicep Curl</h2>
            <div class="counter" id="count">0</div>
        </div>

        <script>
            let ws = new WebSocket(`ws://${window.location.host}/ws`);
            let currentExercise = 'bicep_curl';
            
            ws.onopen = function() {
                console.log('Connected to server');
            };
            
            ws.onmessage = function(event) {
                const data = JSON.parse(event.data);
                document.getElementById('count').textContent = data[currentExercise].count;
            };
            
            function selectExercise(exercise) {
                currentExercise = exercise;
                
                // Update UI
                document.getElementById('currentExercise').textContent = 
                    `Current Exercise: ${exercise === 'bicep_curl' ? 'Bicep Curl' : 'Pushup'}`;
                
                // Update active button
                document.getElementById('bicepBtn').classList.remove('active');
                document.getElementById('pushupBtn').classList.remove('active');
                
                if (exercise === 'bicep_curl') {
                    document.getElementById('bicepBtn').classList.add('active');
                } else {
                    document.getElementById('pushupBtn').classList.add('active');
                }
                
                // Send to server
                ws.send(JSON.stringify({exercise: exercise}));
            }
        </script>
    </body>
    </html>
    """

# REST API endpoints
@app.get("/stats")
async def get_stats():
    return exercise_stats

@app.post("/reset")
async def reset_counters():
    exercise_stats["bicep_curl"]["count"] = 0
    exercise_stats["pushup"]["count"] = 0
    return {"message": "Counters reset successfully"}

@app.post("/select/{exercise_type}")
async def select_exercise(exercise_type: str):
    global current_exercise
    if exercise_type in ["bicep_curl", "pushup"]:
        current_exercise = exercise_type
        return {"message": f"Selected exercise: {exercise_type}", "success": True}
    else:
        return {"message": "Invalid exercise type. Use 'bicep_curl' or 'pushup'", "success": False}

# Function to process webcam feed and count exercises
def process_video():
    # Set up video capture
    cap = cv2.VideoCapture(0)  # 0 for webcam
    
    # Flag to track if exit button is clicked
    exit_button_clicked = False
    
    while cap.isOpened() and not exit_button_clicked:
        success, image = cap.read()
        if not success:
            print("Failed to read from webcam")
            break
        
        # Flip the image horizontally for a mirror effect
        image = cv2.flip(image, 1)
        height, width, _ = image.shape
        
        # Convert the BGR image to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image with MediaPipe Pose
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            # Extract landmarks of interest
            landmarks = results.pose_landmarks.landmark
            
            if current_exercise == "bicep_curl":
                # Process bicep curl
                process_bicep_curl(landmarks, width, height, image)
            else:
                # Process pushup
                process_pushup(landmarks, width, height, image)
        
        # Create a fullscreen window
        fullscreen = np.zeros((height, width, 3), dtype=np.uint8)
        fullscreen = image.copy()
        
        # Add larger exercise count display
        cv2.putText(fullscreen, f"{current_exercise.replace('_', ' ').title()}", 
                   (width//2 - 150, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Display count in large font at the center top
        cv2.putText(fullscreen, f"Count: {exercise_stats[current_exercise]['count']}", 
                   (width//2 - 120, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)
        
        # Add a red exit button in the top right corner
        exit_button_size = 20
        exit_button_margin = 10
        exit_button_pos = (width - exit_button_size - exit_button_margin, exit_button_margin)
        exit_button_end = (width - exit_button_margin, exit_button_size + exit_button_margin)
        
        # Draw red rectangle for exit button
        cv2.rectangle(fullscreen, exit_button_pos, exit_button_end, (0, 0, 255), -1)
        
        # Draw X symbol on the button
        x_margin = 10
        cv2.line(fullscreen, 
                (exit_button_pos[0] + x_margin, exit_button_pos[1] + x_margin), 
                (exit_button_end[0] - x_margin, exit_button_end[1] - x_margin), 
                (255, 255, 255), 3)
        cv2.line(fullscreen, 
                (exit_button_pos[0] + x_margin, exit_button_end[1] - x_margin), 
                (exit_button_end[0] - x_margin, exit_button_pos[1] + x_margin), 
                (255, 255, 255), 3)
        
        # Create a fullscreen window and show the image with annotations
        cv2.namedWindow('Exercise Tracker', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Exercise Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow('Exercise Tracker', fullscreen)
        
        # Get keyboard and mouse events
        key = cv2.waitKey(5) & 0xFF
        
        # Break the loop if 'q' is pressed
        if key == ord('q'):
            break
            
        # Check for mouse clicks on the exit button
        def mouse_callback(event, x, y, flags, param):
            nonlocal exit_button_clicked
            if event == cv2.EVENT_LBUTTONDOWN:
                if (exit_button_pos[0] <= x <= exit_button_end[0] and 
                    exit_button_pos[1] <= y <= exit_button_end[1]):
                    exit_button_clicked = True
        
        # Set mouse callback for the window
        cv2.setMouseCallback('Exercise Tracker', mouse_callback)
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

# Function to process bicep curl
def process_bicep_curl(landmarks, width, height, image):
    # Get coordinates for key points
    shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * width,
               landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * height]
    elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * width,
            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * height]
    wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * width,
            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * height]
    
    # Calculate elbow angle
    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    
    # Draw key points
    for point in [shoulder, elbow, wrist]:
        cv2.circle(image, (int(point[0]), int(point[1])), 8, (0, 255, 0), -1)
    
    # Draw connecting lines
    cv2.line(image, (int(shoulder[0]), int(shoulder[1])), 
             (int(elbow[0]), int(elbow[1])), (255, 255, 255), 2)
    cv2.line(image, (int(elbow[0]), int(elbow[1])), 
             (int(wrist[0]), int(wrist[1])), (255, 255, 255), 2)
    
    # Display angle
    cv2.putText(image, f"{int(elbow_angle)}", (int(elbow[0]) - 50, int(elbow[1])), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Bicep curl logic
    if elbow_angle > 160:
        exercise_stats["bicep_curl"]["stage"] = "down"
    elif elbow_angle < 30 and exercise_stats["bicep_curl"]["stage"] == "down":
        exercise_stats["bicep_curl"]["stage"] = "up"
        exercise_stats["bicep_curl"]["count"] += 1
        # Create task to broadcast stats
        asyncio.run(broadcast_stats())

# Function to process pushup
def process_pushup(landmarks, width, height, image):
    # Get coordinates for pushup analysis
    left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * width,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * height]
    left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * width,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * height]
    left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * width,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * height]
    
    right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * width,
                     landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * height]
    right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * width,
                  landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * height]
    right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * width,
                  landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * height]
    
    # Calculate angles for both arms
    left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
    right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
    
    # Take the average angle
    avg_angle = (left_angle + right_angle) / 2
    
    # Draw key points with larger circles for better visibility
    key_points = [left_shoulder, left_elbow, left_wrist, right_shoulder, right_elbow, right_wrist]
    for point in key_points:
        cv2.circle(image, (int(point[0]), int(point[1])), 15, (0, 255, 0), -1)
    
    # Draw connecting lines for both arms with thicker lines
    cv2.line(image, (int(left_shoulder[0]), int(left_shoulder[1])), 
             (int(left_elbow[0]), int(left_elbow[1])), (255, 255, 255), 4)
    cv2.line(image, (int(left_elbow[0]), int(left_elbow[1])), 
             (int(left_wrist[0]), int(left_wrist[1])), (255, 255, 255), 4)
             
    cv2.line(image, (int(right_shoulder[0]), int(right_shoulder[1])), 
             (int(right_elbow[0]), int(right_elbow[1])), (255, 255, 255), 4)
    cv2.line(image, (int(right_elbow[0]), int(right_elbow[1])), 
             (int(right_wrist[0]), int(right_wrist[1])), (255, 255, 255), 4)
    
    # Display arm angles in a more visible way
    cv2.putText(image, f"Left Arm: {int(left_angle)}°", (int(width/4) - 100, height - 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(image, f"Right Arm: {int(right_angle)}°", (int(width*3/4) - 100, height - 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3, cv2.LINE_AA)
    
    # Display average angle
    cv2.putText(image, f"Avg Angle: {int(avg_angle)}°", (width//2 - 120, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3, cv2.LINE_AA)
    
    # Pushup logic: when arms bend below threshold and then straighten
    if avg_angle < 90:  # Arms bent
        exercise_stats["pushup"]["stage"] = "down"
    elif avg_angle > 160 and exercise_stats["pushup"]["stage"] == "down":  # Arms extended
        exercise_stats["pushup"]["stage"] = "up"
        exercise_stats["pushup"]["count"] += 1
        # Create task to broadcast stats
        asyncio.run(broadcast_stats())

# Function to run FastAPI server in a separate thread
def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    # Start FastAPI server in a separate thread
    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()
    
    # Run the video processing in the main thread
    print("Starting exercise tracker. Press 'q' to quit.")
    print("Access web interface at http://localhost:8000")
    process_video()