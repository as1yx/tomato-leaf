FRAME_WIDTH = 640
FRAME_HEIGHT = 480
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 360
VIDEO_Y = 64
# Centered 320 px square on the single 640x360 stream. Offset into the LCD canvas.
ROI = (160, VIDEO_Y + 20, 320, 320)
INPUT_SIZE = 224

# Initial CanMV LAB ranges. Check them on the actual mat and leaves.
BLUE_LAB = (8, 88, -35, 100, -128, -15)
GREEN_LAB = (12, 95, -128, -8, 0, 127)
GLARE_LAB = (90, 100, -12, 12, -12, 12)
MIN_LEAF_PX = 756
MAX_LEAF_FRACTION = 0.92
EDGE_MARGIN = 2
MIN_EDGE_PX = 10
MAX_GLARE_FRACTION = 0.10
CAPTURE_FPS = 12
CAPTURE_TIMEOUT_MS = 500
TO_IDE = False
