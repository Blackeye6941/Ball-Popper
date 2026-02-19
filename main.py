import mediapipe as mp
import cv2
import time
import math
import socket

sock = socket.socket(socket.AF_INET, socket.DGRAM)
server_addr = ("127.0.0.1", 5055)

# 1. Define the callback function (already referenced in your options)
def print_result(result: mp.tasks.vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    touch = 0
    if result.hand_world_landmarks:
        for hand_world_landmarks in result.hand_world_landmarks:
            # 1. Get coordinates for Thumb Tip (4) and Index Tip (8)
            thumb_tip = hand_world_landmarks[4]
            index_tip = hand_world_landmarks[8]

            h, w, c = frame.shape
            cx, cy = int(index_tip.x * w), int(index_tip.y*h)
            print(f"x={cx}, y={cy}")

            # 2. Calculate Euclidean Distance: sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2)
            distance = math.sqrt(
                (index_tip.x - thumb_tip.x)**2 +
                (index_tip.y - thumb_tip.y)**2 +
                (index_tip.z - thumb_tip.z)**2
            )

            # 3. Threshold (approx. 0.02 to 0.04 meters / 2-4 cm)
            # Adjust this value based on your hand size/sensitivity
            threshold = 0.07 

            if distance < threshold:
                print(f"TOUCH DETECTED! Distance: {distance:.4f}m")
                
            else:
                print(f"No touch. Distance: {distance:.4f}m")


# 2. Setup Options
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
 min_tracking_confidence=0.3,
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

# 3. Initialize and use the Landmarker
with HandLandmarker.create_from_options(options) as landmarker:

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, frame = cap.read()
        cv2.flip(frame, 0)
        if not success: break
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        
        # 5. Detect asynchronously
        frame_timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, frame_timestamp_ms)
        # Display results if needed (using cv2)
        cv2.imshow('Hand Landmarker', frame)
        if cv2.waitKey(1) & 0xFF == 27: # ESC to exit
            break
    cap.release()
    cv2.destroyAllWindows()


''' if hands:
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
'''


