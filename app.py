import cv2
import mediapipe as mp
import pyautogui

# -----------------------------
# Setup
# -----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

screen_width, screen_height = pyautogui.size()

# -----------------------------
# Main loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not grabbed, retrying...")
        cap.release()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            x_tip = handLms.landmark[8].x
            y_tip = handLms.landmark[8].y
            pyautogui.moveTo(int(screen_width * x_tip), int(screen_height * y_tip))

    cv2.imshow("AI Virtual Mouse", frame)

    # Press ESC or 'q' to stop manually
    key = cv2.waitKey(5) & 0xFF
    if key == 27 or key == ord('q'):
        print("🛑 Program stopped manually.")
        break

cap.release()
cv2.destroyAllWindows()

