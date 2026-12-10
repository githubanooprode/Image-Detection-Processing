"""
Real-time human pose detection with MediaPipe Pose and OpenCV.

Detects 33 body landmarks per frame, draws the skeleton, shows FPS and
the angle of the right elbow as an example of using landmarks for
measurement (e.g. exercise counting, ergonomics, robot teleoperation).

Usage:
    python Pose_Detection.py              # webcam 0
    python Pose_Detection.py video.mp4    # video file
Press 'q' to quit.
"""
import sys
import time
import math

import cv2
import mediapipe as mp


class PoseDetector:
    """Thin wrapper around MediaPipe Pose."""

    def __init__(self, detection_conf=0.5, tracking_conf=0.5, model_complexity=1):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.results = None

    def find_pose(self, img, draw=True):
        """Run pose estimation on a BGR image and optionally draw the skeleton."""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(rgb)
        if draw and self.results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                img, self.results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
            )
        return img

    def find_positions(self, img):
        """Return a list of (id, x_px, y_px) for all detected landmarks."""
        landmarks = []
        if self.results and self.results.pose_landmarks:
            h, w = img.shape[:2]
            for idx, lm in enumerate(self.results.pose_landmarks.landmark):
                landmarks.append((idx, int(lm.x * w), int(lm.y * h)))
        return landmarks

    @staticmethod
    def angle(p1, p2, p3):
        """Angle in degrees at point p2 formed by p1-p2-p3 (each (x, y))."""
        a = math.degrees(
            math.atan2(p3[1] - p2[1], p3[0] - p2[0])
            - math.atan2(p1[1] - p2[1], p1[0] - p2[0])
        )
        a = abs(a)
        return 360 - a if a > 180 else a


def main(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source}")
        return

    detector = PoseDetector()
    prev_time = time.time()

    while True:
        ok, img = cap.read()
        if not ok:
            break

        img = detector.find_pose(img)
        lms = detector.find_positions(img)

        # Example measurement: right elbow angle (shoulder 12, elbow 14, wrist 16)
        if len(lms) > 16:
            shoulder, elbow, wrist = lms[12][1:], lms[14][1:], lms[16][1:]
            elbow_angle = detector.angle(shoulder, elbow, wrist)
            cv2.circle(img, elbow, 8, (0, 0, 255), cv2.FILLED)
            cv2.putText(img, f"{int(elbow_angle)} deg", (elbow[0] + 10, elbow[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        now = time.time()
        fps = 1 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(img, f"FPS: {int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Pose Detection", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 0)
