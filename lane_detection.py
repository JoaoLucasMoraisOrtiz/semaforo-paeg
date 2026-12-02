import cv2
import numpy as np

MIN_SLOPE = 0.5


def _x_at(lines, y):
    """Averages the segments of one lane border and returns its x at height y."""
    x1, y1, x2, y2 = np.mean(lines, axis=0)
    if x2 == x1:
        return x1
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return (y - intercept) / slope


def detect_lane_borders(frame, roi_bottom=1.0):
    """
    Finds the left and right borders of the ego-lane with classical computer vision
    (Canny + Hough). Returns (left_x, right_x, reference_y): the x of each border at
    reference_y, or None for a border that was not found.

    roi_bottom is the fraction of the height where the search region ends, so the
    car hood/dashboard at the bottom of dashcam footage can be excluded.
    """
    height, width = frame.shape[:2]
    roi_top = height // 2
    roi_end = int(height * roi_bottom)
    reference_y = roi_top + 50

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    mask[roi_top:roi_end, :] = 255
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, threshold=50, minLineLength=40, maxLineGap=150)

    left_lines = []
    right_lines = []
    if lines is not None:
        # reshape: OpenCV 4 returns (N, 1, 4) and OpenCV 5 returns (N, 4)
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            # Filter lines by slope to find distinct left and right lanes
            if slope < -MIN_SLOPE and x1 < width / 2 and x2 < width / 2:
                left_lines.append((x1, y1, x2, y2))
            elif slope > MIN_SLOPE and x1 > width / 2 and x2 > width / 2:
                right_lines.append((x1, y1, x2, y2))

    left_x = _x_at(left_lines, reference_y) if left_lines else None
    right_x = _x_at(right_lines, reference_y) if right_lines else None
    return left_x, right_x, reference_y


def detect_ego_lane(frame, roi_bottom=1.0):
    """
    Detects the ego-lane center in a single frame.

    Returns (lane_center_x, reference_y, status):
      - lane_center_x: x of the lane center at reference_y, or None when it cannot
        be estimated;
      - status: 'ok' (both borders found), 'partial' (only one border, the lane
        width is unknown so no center is estimated), 'none' (no border found) or
        'invalid' (borders found but geometrically inconsistent).
    """
    width = frame.shape[1]
    left_x, right_x, reference_y = detect_lane_borders(frame, roi_bottom)
    if left_x is None and right_x is None:
        return None, reference_y, 'none'
    if left_x is None or right_x is None:
        return None, reference_y, 'partial'
    lane_center_x = int((left_x + right_x) / 2)
    if left_x >= right_x or not 0 <= lane_center_x < width:
        return None, reference_y, 'invalid'
    return lane_center_x, reference_y, 'ok'


class LaneTracker:
    """
    Temporal memory for the lane center, across inferences.

    Single-frame detection fails exactly where the TARGET matters most: inside
    intersections there are no lane markings, and in narrow (vertical) footage often
    only one border is visible. Two estimates fill those gaps, each reported with its
    own status so the output never pretends it saw both borders:
      - 'one_border': only one border found; the center is that border plus/minus half
        of the last lane width measured with both borders (in the last `max_age`
        inferences);
      - 'held': nothing usable in this frame; reuse the last center for up to
        `max_age` inferences (at --skip-frames 1 on 30 FPS video, 15 = 1 second).
    With max_age=0 only same-frame measurements are used ('ok'), like detect_ego_lane.
    """

    def __init__(self, max_age=15):
        self.max_age = max_age
        self.center = None
        self.center_age = None     # inferences since the center was last measured
        self.lane_width = None
        self.width_age = None

    def _tick(self):
        if self.center_age is not None:
            self.center_age += 1
        if self.width_age is not None:
            self.width_age += 1

    def update(self, frame, roi_bottom=1.0):
        """Returns (lane_center_x, reference_y, status) like detect_ego_lane, with the
        extra statuses 'one_border' and 'held'."""
        self._tick()
        width = frame.shape[1]
        left_x, right_x, reference_y = detect_lane_borders(frame, roi_bottom)

        if left_x is not None and right_x is not None:
            center = (left_x + right_x) / 2
            if left_x < right_x and 0 <= center < width:
                self.center, self.center_age = center, 0
                self.lane_width, self.width_age = right_x - left_x, 0
                return int(center), reference_y, 'ok'
            status = 'invalid'
        elif left_x is not None or right_x is not None:
            status = 'partial'
            if self.lane_width is not None and self.width_age <= self.max_age:
                center = left_x + self.lane_width / 2 if left_x is not None else right_x - self.lane_width / 2
                if 0 <= center < width:
                    self.center, self.center_age = center, 0
                    return int(center), reference_y, 'one_border'
        else:
            status = 'none'

        if self.center is not None and self.center_age <= self.max_age:
            return int(self.center), reference_y, 'held'
        return None, reference_y, status
