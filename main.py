import cv2
import socket
import numpy as np
import time
from cvzone.HandTrackingModule import HandDetector

#CONFIG

WIDTH, HEIGHT = 1920, 1080
UDP_IP = "127.0.0.1"
UDP_PORT = 5052
SPEED_THRESHOLD = 65
COOLDOWN_TIME = 0.5

#NETWORK
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

#CAMERA
cap = cv2.VideoCapture(0)
cap.set(3, WIDTH)
cap.set(4, HEIGHT)
detector = HandDetector(maxHands=1, detectionCon=0.8)

prev_pos = None
last_shot = 0

print("Vision Engine Started");

while True:
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img, draw=True)

    curr_time = time.time()
    data_string = ""

    if hands:
        #Landmark(Index finger)
        lmList = hands[0]['lmList']
        curr_pos = np.array(lmList[8][0], lmList[8][1])

        is_shot = 0
        if prev_pos is not None:
            speed = np.linalg.norm(curr_pos - prev_pos)
            if(speed > SPEED_THRESHOLD):
                if(curr_time - last_shot) > COOLDOWN_TIME:
                    is_shot = 1
                    last_shot = curr_time
                    print("Fired")
                else:
                    print("Cooldown")
        prev_pos = curr_pos

        norm_x = round(curr_pos[0] / WIDTH, 3)
        norm_y = round(curr_pos[1] / HEIGHT, 3)

        data_string = f"{norm_x},{norm_y},{is_shot}"
        sock.sendto(str.encode(data_string), UDP_IP, UDP_PORT)

        if(curr_time - last_shot) > COOLDOWN_TIME:
            cv2.putText(img, "READY", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(img, "RELOADING", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Vision Engine (Sender)", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
