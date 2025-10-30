import mediapipe as mp 
import cv2
import numpy as np
import serial


MIRROR = True
SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUD_RATE = 9600
SERIAL_TIMEOUT = 1.0

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[warn] cannot open camera.")
        return

    ser = None
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD_RATE, timeout=SERIAL_TIMEOUT)
        print(f"[info] opened serial port {SERIAL_PORT} @ {SERIAL_BAUD_RATE} baud")
    except serial.SerialException as exc:
        print(f"[warn] serial unavailable: {exc}")

    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.75,min_tracking_confidence=0.8
    ) as hands:
        try:
            while True:
                ret, frame = cap.read()
                if MIRROR:
                    frame = cv2.flip(frame, 1)
                if not ret:
                    print("[warn] cannot receive frame.")
                    break
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp.solutions.hands.HAND_CONNECTIONS,
                        )
                        lm = np.array([[pt.x, pt.y, pt.z] for pt in hand_landmarks.landmark], dtype=float)
                        
                        angles = finger_angles(lm)
                        
                        servo = angles_to_servo(angles)

                        angles_str = np.array2string(angles, formatter={"float_kind": lambda x: f"{x:.2f}"})
                        print("[info] angles:", angles_str)    
                        print("[info] servos:", servo)   

                        if ser and ser.is_open:
                            send_servo_positions(ser, servo)
                cv2.imshow("MediaPipe Hands", frame)
                
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            if ser and ser.is_open:
                ser.close()
                print("[info] serial port closed")

def simple_angle(p1, p2, p3):
    """Basit 3 nokta açı hesaplama"""
    v1 = p1 - p2  # p2'den p1'e vektör
    v2 = p3 - p2  # p2'den p3'e vektör
    
    # Vektör uzunlukları
    len1 = np.linalg.norm(v1)
    len2 = np.linalg.norm(v2)
    
    if len1 < 1e-6 or len2 < 1e-6:
        return 0.0
    
    # Açı hesaplama (derece)
    cos_angle = np.dot(v1, v2) / (len1 * len2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Güvenli aralık
    angle = np.degrees(np.arccos(cos_angle))
    
    return angle

def finger_angles(lm):
    """Basit parmak açıları - sadece MCP-PIP-DIP"""
    
    # Başparmak: 2-3-4 (MCP-IP-TIP)
    thumb = simple_angle(lm[2], lm[3], lm[4])
    
    # İşaret parmağı: 5-6-7 (MCP-PIP-DIP)  
    index = simple_angle(lm[5], lm[6], lm[7])
    
    # Orta parmak: 9-10-11 (MCP-PIP-DIP)
    middle = simple_angle(lm[9], lm[10], lm[11])
    
    # Yüzük parmağı: 13-14-15 (MCP-PIP-DIP)
    ring = simple_angle(lm[13], lm[14], lm[15])
    
    # Serçe parmak: 17-18-19 (MCP-PIP-DIP)
    pinky = simple_angle(lm[17], lm[18], lm[19])
    
    return np.array([thumb, index, middle, ring, pinky], dtype=float)

def angles_to_servo(angles, open_angles=[170, 165, 165, 165, 160], 
                    closed_angles=[40, 75, 55, 60, 50]):
    open_angles = np.array(open_angles, dtype=float)
    closed_angles = np.array(closed_angles, dtype=float)
    
    normalized = (open_angles - angles) / (open_angles - closed_angles + 0.001)
    normalized = np.clip(normalized, 0, 1)
    
    servo_us = 1500 - (normalized * (1500 - 500))
    servo_us = np.clip(servo_us, 500, 1500).astype(int)
    
    return servo_us


def send_servo_positions(serial_connection, servo_values):
    """Send servo positions as CSV over the serial link."""
    payload = ",".join(str(value) for value in servo_values)
    message = f"{payload}\n".encode("ascii")
    try:
        serial_connection.write(message)
    except serial.SerialException as exc:
        print(f"[warn] serial write failed: {exc}")

if __name__ == "__main__":
    main()
