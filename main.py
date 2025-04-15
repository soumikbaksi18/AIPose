import cv2
import numpy as np
import mediapipe as mp
import math
import uvicorn
import asyncio
import threading

from fastapi import FastAPI, WebSocket, BackgroundTasks
from fastapi.responses import HTMLResponse

app = FastAPI(title="Exercise Tracker API")

exit_clicked = False
current_exercise = "bicep_curl"
video_thread = None
video_thread_lock = threading.Lock()

exercise_stats = {
    "bicep_curl": {"count": 0, "stage": None},
    "pushup": {"count": 0, "stage": None},
    "pullups": {"count": 0, "stage": None},
    "squats": {"count": 0, "stage": None},
    "leg_press": {"count": 0, "stage": None},
    "bench_press": {"count": 0, "stage": None}
}

connected_clients = []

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


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global current_exercise
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data:
                current_exercise = data.strip('"')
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


@app.post("/select/{exercise_type}")
async def select_exercise(exercise_type: str):
    global current_exercise, video_thread, exit_clicked
    if exercise_type not in exercise_stats:
        return {"message": "Invalid exercise type", "success": False}
    current_exercise = exercise_type
    exercise_stats[exercise_type]["count"] = 0
    exercise_stats[exercise_type]["stage"] = None
    with video_thread_lock:
        if video_thread is None or not video_thread.is_alive():
            exit_clicked = False
            video_thread = threading.Thread(target=process_video, daemon=True)
            video_thread.start()
    return {"message": f"{exercise_type} started", "success": True}


@app.post("/stop")
async def stop_tracking():
    global exit_clicked
    exit_clicked = True
    return {"message": "Tracking stopped"}


def draw_landmarks_and_connections(image, results):
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
    )


def process_video():
    global exit_clicked
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam failed to open")
        return

    while cap.isOpened() and not exit_clicked:
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.flip(frame, 1)
        h, w, _ = image.shape
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)

        if results.pose_landmarks:
            draw_landmarks_and_connections(image, results)
            lm = results.pose_landmarks.landmark
            if current_exercise == "bicep_curl":
                process_generic(lm, w, h, image, "bicep_curl",
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                    mp_pose.PoseLandmark.RIGHT_WRIST,
                    down_angle=150, up_angle=40)
            elif current_exercise == "squats":
                process_generic(lm, w, h, image, "squats",
                    mp_pose.PoseLandmark.RIGHT_HIP,
                    mp_pose.PoseLandmark.RIGHT_KNEE,
                    mp_pose.PoseLandmark.RIGHT_ANKLE,
                    down_angle=90, up_angle=160)
            elif current_exercise == "pullups":
                process_generic(lm, w, h, image, "pullups",
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                    mp_pose.PoseLandmark.RIGHT_WRIST,
                    down_angle=160, up_angle=40)
            elif current_exercise == "leg_press":
                process_generic(lm, w, h, image, "leg_press",
                    mp_pose.PoseLandmark.RIGHT_HIP,
                    mp_pose.PoseLandmark.RIGHT_KNEE,
                    mp_pose.PoseLandmark.RIGHT_ANKLE,
                    down_angle=90, up_angle=160)
            elif current_exercise == "bench_press":
                process_generic(lm, w, h, image, "bench_press",
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                    mp_pose.PoseLandmark.RIGHT_WRIST,
                    down_angle=160, up_angle=30)

        cv2.putText(image, f"{current_exercise.replace('_',' ').title()} | Count: {exercise_stats[current_exercise]['count']}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Exercise Tracker", image)
        if cv2.waitKey(1) & 0xFF == ord('q') or exit_clicked:
            break

    cap.release()
    cv2.destroyAllWindows()


def process_generic(lm, w, h, img, name, p1, p2, p3, down_angle, up_angle):
    a = [lm[p1.value].x * w, lm[p1.value].y * h]
    b = [lm[p2.value].x * w, lm[p2.value].y * h]
    c = [lm[p3.value].x * w, lm[p3.value].y * h]
    angle = calculate_angle(a, b, c)

    for pt in [a, b, c]:
        cv2.circle(img, (int(pt[0]), int(pt[1])), 8, (255,255,255), -1)
    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0,255,255), 2)
    cv2.line(img, (int(b[0]), int(b[1])), (int(c[0]), int(c[1])), (0,255,255), 2)

    cv2.putText(img, str(int(angle)), (int(b[0]) - 30, int(b[1]) + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    if angle > down_angle:
        exercise_stats[name]["stage"] = "down"
    if angle < up_angle and exercise_stats[name]["stage"] == "down":
        exercise_stats[name]["stage"] = "up"
        exercise_stats[name]["count"] += 1
        asyncio.run(broadcast_stats())


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
