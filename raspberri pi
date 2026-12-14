from picamera2 import Picamera2
from libcamera import Transform
import cv2
import numpy as np
from time import sleep
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from gpiozero import LED, Button

eye_cascade = cv2.CascadeClassifier('/home/user/haarcascades/haarcascade_eye.xml')
face_cascade = cv2.CascadeClassifier('/home/user/haarcascades/haarcascade_frontalface_default.xml')

button = Button(18)
exit_but = Button(26)
red = LED(17)
green = LED(27)
yellow = LED(23)
blue = LED(25)

loaded_model = load_model('/boot/overlays/cataract_model.h5')

for _ in range(4):
    red.on()
    green.on()
    yellow.on()
    blue.on()
    sleep(0.5)
    red.off()
    green.off()
    yellow.off()
    blue.off()
    sleep(0.5)

camera = Picamera2()
config = camera.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    transform=Transform(hflip=0, vflip=0)
)
camera.configure(config)
camera.start()
sleep(2)
camera.set_controls({"AwbEnable": True})  

print("กดปุ่มสีขาวเพื่อถ่าย หรือปุ่มสีเหลืองเพื่อออก")
blue.on()

def is_valid_eye(w, h):
    aspect_ratio = w / h
    return 0.3 < aspect_ratio < 3.5 and 5 < w < 200 and 5 < h < 200

while True:
    frame = camera.capture_array("main")
    frame = np.ascontiguousarray(frame[:, :, :3])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    eye_detected = False
    eye_frame = []

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)

        valid_eyes = []
        for (ex, ey, ew, eh) in eyes:
            if ey + eh < h // 2 and is_valid_eye(ew, eh):
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                valid_eyes.append((ex + x, ey + y, ew, eh, eye_img))  

        if len(valid_eyes) >= 2:
            valid_eyes = sorted(valid_eyes, key=lambda e: e[0])[:2]
            eye_labels = ["left", "right"] if valid_eyes[0][0] < valid_eyes[1][0] else ["right", "left"]
            for i, (ex, ey, ew, eh, eye_img) in enumerate(valid_eyes):
                cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                cv2.putText(frame, eye_labels[i], (ex, ey - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                eye_frame.append(eye_img)
            eye_detected = True

        elif len(valid_eyes) == 1:
            (ex, ey, ew, eh, eye_img) = valid_eyes[0]
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            cv2.putText(frame, "eye", (ex, ey - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            eye_frame.append(eye_img)
            eye_detected = True

    cv2.imshow("Face & Eye Detection + Cataract Classification", frame)
    cv2.waitKey(1)

    if button.is_pressed:
        blue.off()
        yellow.blink(on_time=0.5, off_time=0.5)

        if eye_detected and eye_frame:
            cataract_found = False
            for ef in eye_frame:
                img = cv2.resize(ef, (150, 150))
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = img_array / 255.0

                prediction = loaded_model.predict(img_array)
                print("Prediction values:", prediction)

                if (prediction[0, 0]) >= 0.1:
                    cataract_found = True

            yellow.off()

            if cataract_found:
                result_text = "ผลลัพธ์: Cataract"
                red.on()
            else:
                result_text = "ผลลัพธ์: Normal"
                green.on()
        else:
            result_text = "ไม่พบตาชัดเจน"
            yellow.off()
            green.blink(on_time=0.5, off_time=0.5)

        print(result_text)
        sleep(5)
        red.off()
        green.off()
        blue.on()

    elif exit_but.is_pressed:
        print("exit")
        break

blue.off()
red.off()
green.off()
camera.stop()
cv2.destroyAllWindows()
