import cv2
import numpy as np
import mediapipe as mp
import math
import uvicorn
import json
import asyncio
import threading

from fastapi import FastAPI, WebSocket, BackgroundTasks
from fastapi.responses import HTMLResponse

app = FastAPI(title="Exercise Tracker API")

exercise_stats = {
    "bicep_curl": {"count": 0, "stage": None},
    "pushup": {"count": 0, "stage": None},
    "pullups": {"count": 0, "stage": None},
    "squats": {"count": 0, "stage": None},
    "leg_press": {"count": 0, "stage": None},
    "bench_press": {"count": 0, "stage": None}
}
current_exercise = "bicep_curl"

video_thread = None
video_thread_lock = threading.Lock()

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return angle if angle <= 180 else 360 - angle

connected_clients = []

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global current_exercise
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            data = json.loads(data)
            if "exercise" in data:
                current_exercise = data["exercise"]
            await websocket.send_json(exercise_stats)
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        connected_clients.remove(websocket)

async def broadcast_stats():
    for ws in connected_clients:
        try:
            await ws.send_json(exercise_stats)
        except:
            pass

@app.get("/stats")
async def get_stats():
    return exercise_stats

@app.post("/reset")
async def reset_counters():
    for ex in exercise_stats.values():
        ex["count"] = 0
        ex["stage"] = None
    return {"message": "Counters reset successfully"}

@app.post("/select/{exercise_type}")
async def select_exercise(exercise_type: str, background_tasks: BackgroundTasks):
    global current_exercise, video_thread
    if exercise_type not in exercise_stats:
        return {"message": "Invalid exercise type. Use one of: bicep_curl, pushup, pullups, squats, leg_press, bench_press", "success": False}
    current_exercise = exercise_type
    exercise_stats[exercise_type]["count"] = 0
    exercise_stats[exercise_type]["stage"] = None
    with video_thread_lock:
        if video_thread is None or not video_thread.is_alive():
            video_thread = threading.Thread(target=process_video, daemon=True)
            video_thread.start()
    return {
        "message": f"Selected '{exercise_type}', counter reset & camera opened.",
        "success": True
    }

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
                <button id="bicep_curl" class="exercise-btn active" onclick="selectExercise('bicep_curl')">Bicep Curl</button>
                <button id="pushup" class="exercise-btn" onclick="selectExercise('pushup')">Pushup</button>
                <button id="pullups" class="exercise-btn" onclick="selectExercise('pullups')">Pullups</button>
                <button id="squats" class="exercise-btn" onclick="selectExercise('squats')">Squats</button>
                <button id="leg_press" class="exercise-btn" onclick="selectExercise('leg_press')">Leg Press</button>
                <button id="bench_press" class="exercise-btn" onclick="selectExercise('bench_press')">Bench Press</button>
            </div>
            <h2 id="currentExercise">Current Exercise: Bicep Curl</h2>
            <div class="counter" id="count">0</div>
        </div>
        <script>
            const exerciseNames = {
                bicep_curl: "Bicep Curl",
                pushup: "Pushup",
                pullups: "Pullups",
                squats: "Squats",
                leg_press: "Leg Press",
                bench_press: "Bench Press"
            };
            let currentExercise = 'bicep_curl';
            let ws = new WebSocket(`ws://${window.location.host}/ws`);
            ws.onopen = () => console.log('Connected to server');
            ws.onmessage = e => {
                const data = JSON.parse(e.data);
                document.getElementById('count').textContent = data[currentExercise].count;
            };
            function selectExercise(ex) {
                currentExercise = ex;
                document.getElementById('currentExercise').textContent = 'Current Exercise: ' + exerciseNames[ex];
                document.querySelectorAll('.exercise-btn').forEach(btn => btn.classList.remove('active'));
                document.getElementById(ex).classList.add('active');
                ws.send(JSON.stringify({ exercise: ex }));
                fetch(`/select/${ex}`, { method: 'POST' });
            }
        </script>
    </body>
    </html>
    """

def process_video():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open webcam")
        return
    exit_clicked = False
    win_w = 0
    def mouse_cb(event, x, y, flags, param):
        nonlocal exit_clicked, win_w
        if event == cv2.EVENT_LBUTTONDOWN:
            if x > win_w - 30 and y < 30:
                exit_clicked = True
    window_name = 'Exercise Tracker'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_cb)
    while cap.isOpened() and not exit_clicked:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame")
            break
        image = cv2.flip(frame, 1)
        h, w, _ = image.shape
        win_w = w
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            if current_exercise == "bicep_curl":
                _process_bicep(lm, w, h, image)
            elif current_exercise == "pushup":
                _process_pushup(lm, w, h, image)
            elif current_exercise == "pullups":
                _process_pullups(lm, w, h, image)
            elif current_exercise == "squats":
                _process_squats(lm, w, h, image)
            elif current_exercise == "leg_press":
                _process_leg_press(lm, w, h, image)
            elif current_exercise == "bench_press":
                _process_bench_press(lm, w, h, image)
        cv2.putText(image,
                    current_exercise.replace('_',' ').title(),
                    (w//2 - 150, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2)
        cv2.putText(image,
                    f"Count: {exercise_stats[current_exercise]['count']}",
                    (w//2 - 120, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)
        cv2.rectangle(image, (w-30, 0), (w, 30), (0,0,255), -1)
        cv2.line(image, (w-25, 5), (w-5, 25), (255,255,255), 2)
        cv2.line(image, (w-25, 25), (w-5, 5), (255,255,255), 2)
        cv2.imshow(window_name, image)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def _process_bicep(lm, w, h, img):
    shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
    elbow    = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
    wrist    = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h]
    angle = calculate_angle(shoulder, elbow, wrist)
    for p in (shoulder, elbow, wrist):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0,255,0), -1)
    cv2.line(img, (int(shoulder[0]), int(shoulder[1])),
             (int(elbow[0]), int(elbow[1])), (255,255,255), 2)
    cv2.line(img, (int(elbow[0]), int(elbow[1])),
             (int(wrist[0]), int(wrist[1])), (255,255,255), 2)
    cv2.putText(img,
                str(int(angle)),
                (int(elbow[0]) - 40, int(elbow[1]) + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if angle > 150:
        exercise_stats["bicep_curl"]["stage"] = "down"
    if angle < 40 and exercise_stats["bicep_curl"]["stage"] == "down":
        exercise_stats["bicep_curl"]["stage"] = "up"
        exercise_stats["bicep_curl"]["count"] += 1
        asyncio.run(broadcast_stats())

def _process_pushup(lm, w, h, img):
    left_shoulder  = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                      lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
    left_elbow     = [lm[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * w,
                      lm[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * h]
    left_wrist     = [lm[mp_pose.PoseLandmark.LEFT_WRIST.value].x * w,
                      lm[mp_pose.PoseLandmark.LEFT_WRIST.value].y * h]
    right_shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                      lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
    right_elbow    = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
                      lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
    right_wrist    = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
                      lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h]
    left_angle  = calculate_angle(left_shoulder, left_elbow, left_wrist)
    right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
    avg_angle   = (left_angle + right_angle) / 2
    for p in (left_shoulder, left_elbow, left_wrist,
              right_shoulder, right_elbow, right_wrist):
        cv2.circle(img, (int(p[0]), int(p[1])), 15, (0,255,0), -1)
    cv2.putText(img,
                str(int(left_angle)),
                (int(left_elbow[0]) - 40, int(left_elbow[1]) + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    cv2.putText(img,
                str(int(right_angle)),
                (int(right_elbow[0]) + 20, int(right_elbow[1]) + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if avg_angle < 90:
        exercise_stats["pushup"]["stage"] = "down"
    if avg_angle > 160 and exercise_stats["pushup"]["stage"] == "down":
        exercise_stats["pushup"]["stage"] = "up"
        exercise_stats["pushup"]["count"] += 1
        asyncio.run(broadcast_stats())

def _process_pullups(lm, w, h, img):
    shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
    elbow = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
    wrist = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h]
    angle = calculate_angle(shoulder, elbow, wrist)
    for p in (shoulder, elbow, wrist):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0,255,0), -1)
    cv2.line(img, (int(shoulder[0]), int(shoulder[1])), (int(elbow[0]), int(elbow[1])), (255,255,255), 2)
    cv2.line(img, (int(elbow[0]), int(elbow[1])), (int(wrist[0]), int(wrist[1])), (255,255,255), 2)
    cv2.putText(img, str(int(angle)), (int(elbow[0])-40, int(elbow[1])+30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if angle > 160:
        exercise_stats["pullups"]["stage"] = "down"
    if angle < 40 and exercise_stats["pullups"]["stage"] == "down":
        exercise_stats["pullups"]["stage"] = "up"
        exercise_stats["pullups"]["count"] += 1
        asyncio.run(broadcast_stats())

def _process_squats(lm, w, h, img):
    hip = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
           lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h]
    knee = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x * w,
            lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y * h]
    ankle = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y * h]
    angle = calculate_angle(hip, knee, ankle)
    for p in (hip, knee, ankle):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0,255,0), -1)
    cv2.line(img, (int(hip[0]), int(hip[1])), (int(knee[0]), int(knee[1])), (255,255,255), 2)
    cv2.line(img, (int(knee[0]), int(knee[1])), (int(ankle[0]), int(ankle[1])), (255,255,255), 2)
    cv2.putText(img, str(int(angle)), (int(knee[0])-40, int(knee[1])+30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if angle < 90:
        exercise_stats["squats"]["stage"] = "down"
    if angle > 160 and exercise_stats["squats"]["stage"] == "down":
        exercise_stats["squats"]["stage"] = "up"
        exercise_stats["squats"]["count"] += 1
        asyncio.run(broadcast_stats())

def _process_leg_press(lm, w, h, img):
    hip = [lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
           lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h]
    knee = [lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x * w,
            lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y * h]
    ankle = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y * h]
    angle = calculate_angle(hip, knee, ankle)
    for p in (hip, knee, ankle):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0,255,0), -1)
    cv2.line(img, (int(hip[0]), int(hip[1])), (int(knee[0]), int(knee[1])), (255,255,255), 2)
    cv2.line(img, (int(knee[0]), int(knee[1])), (int(ankle[0]), int(ankle[1])), (255,255,255), 2)
    cv2.putText(img, str(int(angle)), (int(knee[0])-40, int(knee[1])+30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if angle < 90:
        exercise_stats["leg_press"]["stage"] = "down"
    if angle > 160 and exercise_stats["leg_press"]["stage"] == "down":
        exercise_stats["leg_press"]["stage"] = "up"
        exercise_stats["leg_press"]["count"] += 1
        asyncio.run(broadcast_stats())

def _process_bench_press(lm, w, h, img):
    shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
    elbow = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
    wrist = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
             lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h]
    angle = calculate_angle(shoulder, elbow, wrist)
    for p in (shoulder, elbow, wrist):
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0,255,0), -1)
    cv2.line(img, (int(shoulder[0]), int(shoulder[1])), (int(elbow[0]), int(elbow[1])), (255,255,255), 2)
    cv2.line(img, (int(elbow[0]), int(elbow[1])), (int(wrist[0]), int(wrist[1])), (255,255,255), 2)
    cv2.putText(img, str(int(angle)), (int(elbow[0])-40, int(elbow[1])+30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    if angle > 160:
        exercise_stats["bench_press"]["stage"] = "down"
    if angle < 30 and exercise_stats["bench_press"]["stage"] == "down":
        exercise_stats["bench_press"]["stage"] = "up"
        exercise_stats["bench_press"]["count"] += 1
        asyncio.run(broadcast_stats())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
