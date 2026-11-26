import cv2
import time

print("======================================")
print("Camera ID Scanner")
print("======================================")

for cam_id in range(0, 8):
    print(f"[TEST] Camera ID {cam_id} ...", end=" ")

    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("FAIL")
        cap.release()
        continue

    time.sleep(0.5)
    ret, frame = cap.read()

    if ret and frame is not None:
        h, w = frame.shape[:2]
        print(f"OK / {w}x{h}")
    else:
        print("OPENED BUT NO FRAME")

    cap.release()

print("======================================")
print("OK로 뜨는 번호를 run_app.bat 최초 실행 시 Camera ID에 입력하면 됩니다.")
input("Press Enter to exit...")
