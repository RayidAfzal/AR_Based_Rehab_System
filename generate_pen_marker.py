"""
Generates the printable ArUco marker used by the Pen Tracing module.

Run this once:
    python generate_pen_marker.py

It creates 'pen_marker.png' in the same folder. Print it so the black
square ends up about 3-4 cm per side. Cut along the outside of the white
border (keep the border: the camera needs it to find the marker), and
tape it flat to a small cardboard tab attached near the tip of a pen or
marker, facing outward so the webcam can see it while the patient writes.
"""

import cv2

ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
MARKER_ID     = 0
IMAGE_SIZE_PX = 600   # print resolution; scale to your printer's DPI

aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

if hasattr(cv2.aruco, "generateImageMarker"):
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, MARKER_ID, IMAGE_SIZE_PX)
else:  # legacy OpenCV (<4.7)
    marker_img = cv2.aruco.drawMarker(aruco_dict, MARKER_ID, IMAGE_SIZE_PX)

# add a white border/quiet zone so detection is more reliable
border = 100   # one marker cell, the minimum quiet zone
bordered = cv2.copyMakeBorder(
    marker_img, border, border, border, border,
    cv2.BORDER_CONSTANT, value=255
)

cv2.imwrite("pen_marker.png", bordered)
print("Saved pen_marker.png — print it, cut it out, and mount it near the pen tip.")
