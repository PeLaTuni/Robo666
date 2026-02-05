#!/usr/bin/env python3

import cv2
import depthai as dai
import contextlib
import numpy as np
import time
import pandas
import matplotlib.pyplot as plt
import socket


def createPipeline(pipeline):
    camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    camRgb.initialControl.setManualFocus(220)
    output = camRgb.requestOutput((300, 600), dai.ImgFrame.Type.NV12, dai.ImgResizeMode.CROP, 30).createOutputQueue()
    return pipeline, output


addr = 'C:/Users/txpela/PycharmProjects/Robo_666/Videos'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')


SERVER_IP = "169.254.214.7"
PORT = 5000

# Template matching
template = cv2.imread('template2.png', 0)
w, h = template.shape[::-1]

# Input and constants
PRESSURE = float(input("Pressure: "))
FLIP = False
RECORD =True
SWITCH = 20
SWAW = 221
REPEATS = 3
SKIP_TOLERANCE = 0.05

# Variables
last_detection = 0
repeats = 0
dists = {"d": [], "i": 0}
bottom_mean = 0
avg_errs = []
all_errs = []
detected = False
save = False
in_progress = False

# Recording stuff
if RECORD:
    out1 = cv2.VideoWriter(f'{addr}/cam1.mp4', -1, 30.0, (300, 600))
    out2 = cv2.VideoWriter(f'{addr}/cam2.mp4', -1, 30.0, (300, 600))


def non_max_suppression(rects, overlapThresh=0.5):
    if len(rects) == 0:
        return []

    # Convert rectangles to float
    boxes = np.array([[x1, y1, x2, y2] for (x1, y1), (x2, y2) in rects], dtype=float)

    pick = []

    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)  # sort by bottom-right y

    while len(idxs) > 0:
        last = idxs[-1]
        pick.append(last)

        xx1 = np.maximum(x1[last], x1[idxs[:-1]])
        yy1 = np.maximum(y1[last], y1[idxs[:-1]])
        xx2 = np.minimum(x2[last], x2[idxs[:-1]])
        yy2 = np.minimum(y2[last], y2[idxs[:-1]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / areas[idxs[:-1]]

        idxs = np.delete(idxs, np.concatenate(([len(idxs)-1],
                        np.where(overlap > overlapThresh)[0])))

    return [rects[i] for i in pick]


for _ in range(20):
    while True:
        with contextlib.ExitStack() as stack:
            deviceInfos = dai.Device.getAllAvailableDevices()
            print(f"Found {len(deviceInfos)} devices")
            if len(deviceInfos) != 2:
                print("Need exactly 2 devices connected for this test.")
                break
            queues = []

            for deviceInfo in deviceInfos:
                pipeline = stack.enter_context(dai.Pipeline())
                device = pipeline.getDefaultDevice()

                print("===Connected to ", deviceInfo.getDeviceId())
                mxId = device.getDeviceId()
                cameras = device.getConnectedCameras()
                usbSpeed = device.getUsbSpeed()
                eepromData = device.readCalibration2().getEepromData()
                print("   >>> Device ID:", mxId)
                print("   >>> Num of cameras:", len(cameras))
                if eepromData.boardName != "":
                    print("   >>> Board name:", eepromData.boardName)
                if eepromData.productName != "":
                    print("   >>> Product name:", eepromData.productName)

                pipeline, output = createPipeline(pipeline)
                pipeline.start()
                queues.append(output)

            while True:
                for i, stream in enumerate(queues):
                    # Video
                    videoIn = stream.get()
                    frame = videoIn.getCvFrame()

                    # Detection
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    res = cv2.matchTemplate(gray_frame, template, cv2.TM_CCOEFF_NORMED)
                    threshold = 0.75
                    loc = np.where(res >= threshold)

                    # Draw rectangles around all matches
                    rectangles = []
                    for pt in zip(*loc[::-1]):  # Switch x and y
                        top_left = pt
                        bottom_right = (pt[0] + w, pt[1] + h)
                        rectangles.append((top_left, bottom_right))
                    rectangles = non_max_suppression(rectangles, overlapThresh=0.5)
                    for (top_left, bottom_right) in rectangles:
                        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)

                    # One rectangle for each marker
                    if len(rectangles) == 2:
                        (x1, y1), _ = rectangles[0]
                        (x2, y2), _ = rectangles[1]
                        center1 = (x1 + w / 2, y1 + h / 2)
                        center2 = (x2 + w / 2, y2 + h / 2)

                        # Check when rectangle in the correct position
                        demand = False
                        if FLIP:
                            demand = (min(y1, y2) < 67 and i == 0) or (96 <= min(y1, y2) <= 98 and i == 1)
                        else:
                            demand = (min(y1, y2) < 67 and i == 1) or (96 <= min(y1, y2) <= 98 and i == 0)
                        if demand:
                            detected = True
                            in_progress = True

                            # Euclidean distance
                            dx = center2[0] - center1[0]
                            dy = center2[1] - center1[1]
                            distance = abs(dy) / SWAW * SWITCH
                            dists["i"] = i if FLIP else abs(i-1)
                            dists["d"].append(distance)

                            # Draw line between rectangles
                            cv2.line(frame, (int(center1[0]), int(center1[1])),
                                     (int(center2[0]), int(center2[1])), (0, 0, 255), 2)

                            # Timing
                            last_detection = time.time()

                    # When the line breaks, the average distance is saved
                    elif detected and not in_progress:
                        detected = False
                        if dists["i"] == 0:
                            avg_errs.append(abs(bottom_mean - float(np.mean(dists["d"]))))
                            bottom_mean = 0
                            repeats += 1
                            print(avg_errs)
                        if dists["i"] == 1:
                            bottom_mean = float(np.mean(dists["d"]))
                        dists["d"] = []

                    # Take average of {REPEATS} amount of runs and save that, then command pressure lower
                    if repeats >= REPEATS:
                        all_errs.append(float(np.mean(avg_errs)))
                        avg_errs = []
                        repeats = 0
                        print(all_errs)

                        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        client.connect((SERVER_IP, PORT))
                        command = b"Message"
                        client.sendall(command)
                        client.close()

                        print(" ")
                        print("New loop")

                    # If the line has remained disconnected for long enough, break it
                    if time.time() - last_detection > SKIP_TOLERANCE:
                        in_progress = False

                    # Recording and visualization
                    cv2.imshow(f"video_device{i}", frame)
                    if RECORD:
                        if i == 0:
                             out1.write(frame)
                        elif i == 1:
                             out2.write(frame)

                if cv2.waitKey(1) == ord('q'):
                    try:
                        if RECORD:
                            out1.release()
                            out2.release()
                        break
                    except Exception:
                        break
        break
    break

# Saving data
pressures = np.linspace(PRESSURE, PRESSURE - 0.2*(len(all_errs)-1), len(all_errs))
data = pandas.DataFrame({"Pressure": pressures, "Slippage": all_errs})
data.to_csv("C:/Users/txpela/PycharmProjects/Robo_666/data/data1.csv")

# Plotting
plt.plot(pressures, all_errs)
plt.xlabel("Pressure (PSIG)")
plt.ylabel("Slippage (mm)")
plt.show()