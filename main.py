
"""
Project: FingerCounter

Description:
    تشخیص دست از طریق وب‌کم، رسم نقاط کلیدی دست و تخمین تعداد انگشت‌های باز.

Requirements:
    - opencv-python
    - mediapipe
    - hand_landmarker.task

Controls:
    Press Q to close the application.
"""

# ==================================================
# 1. Import Libraries
# ==================================================

import cv2
import mediapipe as mp
import math
from pathlib import Path


# ==================================================
# 2. Project Paths
# ==================================================
# پیدا کردن مسیر پوشه‌ای که فایل main.py داخل آن قرار دارد
PROJECT_DIR = Path(__file__).resolve().parent

# ساخت مسیر کامل فایل مدل تشخیص دست
MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"

# بررسی وجود فایل مدل پیش از اجرای برنامه
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Hand detection model not found: {MODEL_PATH}"
    )


# ==================================================
# 3. Hand Detection Setup
# ==================================================
# آماده‌سازی MediaPipe برای شناسایی حداکثر دو دست

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
DrawingUtils = mp.tasks.vision.drawing_utils
HandConnections = mp.tasks.vision.HandLandmarksConnections

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

detector = HandLandmarker.create_from_options(options)


# ==================================================
# 4. Camera Initialization
# ==================================================
# باز کردن وب‌کم پیش‌فرض

camera = cv2.VideoCapture(0)
timestamp_ms = 0

if not camera.isOpened():
    print("Error: Could not open the camera.")
    detector.close()
    raise SystemExit


# ==================================================
# 5. Finger Counting Logic
# ==================================================
# تخمین تعداد انگشت‌های باز با استفاده از نقاط کلیدی دست

def count_fingers(hand):

    fingers = 0

    # نقاط مربوط به نوک و مفصل چهار انگشت اصلی
    finger_pairs = [
        (8, 6),    # Index Finger
        (12, 10),  # Middle Finger
        (16, 14),  # Ring Finger
        (20, 18)   # Pinky Finger
    ]

    # بررسی باز بودن چهار انگشت اصلی
    for tip, joint in finger_pairs:
        if hand[tip].y < hand[joint].y:
            fingers += 1

    # محاسبه فاصله هندسی بین دو نقطه
    def distance(point_a, point_b):
        return math.hypot(
            point_a.x - point_b.x,
            point_a.y - point_b.y
        )

    # بررسی وضعیت شست
    thumb_tip = hand[4]
    thumb_joint = hand[3]
    index_base = hand[5]

    tip_distance = distance(thumb_tip, index_base)
    joint_distance = distance(thumb_joint, index_base)

    if tip_distance > joint_distance:
        fingers += 1

    return fingers


# ==================================================
# 6. Main Processing Loop
# ==================================================
# دریافت تصویر، تشخیص دست، شمارش انگشت‌ها و نمایش نتیجه

try:

    while True:

        # دریافت فریم از دوربین
        success, frame = camera.read()

        if not success:
            print("Error: Unable to read from camera.")
            break

        # آینه‌ای کردن تصویر برای نمایش طبیعی‌تر
        frame = cv2.flip(frame, 1)

        # تبدیل رنگ تصویر از BGR به RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # تبدیل تصویر به فرمت قابل پردازش توسط MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # محاسبه زمان فریم بر حسب میلی‌ثانیه
        current_timestamp = int(
            cv2.getTickCount() /
            cv2.getTickFrequency() * 1000
        )

        timestamp_ms = max(
            timestamp_ms + 1,
            current_timestamp
        )

        # تشخیص دست‌ها و نقاط کلیدی آن‌ها
        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        hands_detected = 0
        total_fingers = 0

        # پردازش دست‌های شناسایی‌شده
        if result.hand_landmarks:

            hands_detected = len(result.hand_landmarks)

            for hand in result.hand_landmarks:

                # رسم نقاط و اتصالات دست روی تصویر
                DrawingUtils.draw_landmarks(
                    frame,
                    hand,
                    HandConnections.HAND_CONNECTIONS
                )

                # محاسبه تعداد انگشت‌های باز
                total_fingers += count_fingers(hand)

        # نمایش تعداد دست‌های شناسایی‌شده
        cv2.putText(
            frame,
            f"Hands: {hands_detected}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        # نمایش مجموع انگشت‌های باز
        cv2.putText(
            frame,
            f"Fingers: {total_fingers}",
            (30, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        # نمایش تصویر نهایی
        cv2.imshow(
            "FingerCounter",
            frame
        )

        # خروج از برنامه با فشردن Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    # آزادسازی منابع دوربین و MediaPipe
    camera.release()
    cv2.destroyAllWindows()
    detector.close()
