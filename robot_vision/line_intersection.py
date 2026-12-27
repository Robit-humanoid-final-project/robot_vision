import cv2 as cv
import numpy as np


L_ORIENTATION_UNKNOWN = 0
L_ORIENTATION_TOP_LEFT = 1
L_ORIENTATION_TOP_RIGHT = 2
L_ORIENTATION_BOTTOM_LEFT = 3
L_ORIENTATION_BOTTOM_RIGHT = 4


def LineIntersection(line_a, line_b):
    ax1, ay1, ax2, ay2 = line_a
    bx1, by1, bx2, by2 = line_b

    a = np.array([ax1, ay1], dtype=np.float32)
    b = np.array([ax2, ay2], dtype=np.float32)
    c = np.array([bx1, by1], dtype=np.float32)
    d = np.array([bx2, by2], dtype=np.float32)
    direction_a = b - a  # 벡터
    direction_b = d - c
    # 외적, 평행 판정
    cross = direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0]
    if abs(cross) < 1e-6:  # 평행한 경우
        return None

    offset = c - a  # 오프셋 벡터
    # t = line A 교차점의 위치, u = line B 교차점의 위치 // 0(start) ~ 1(end)
    t = (offset[0] * direction_b[1] - offset[1] * direction_b[0]) / cross
    u = (offset[0] * direction_a[1] - offset[1] * direction_a[0]) / cross
    # 선분을 살짝 벗어난 경우까지 인정
    if not (-0.15 <= t <= 1.15 and -0.15 <= u <= 1.15):
        return None
    return a + t * direction_a  # == (c + u * dir_b)


def FindIntersection(gray_img, bbox):
    x1, y1, x2, y2 = bbox  # bounding box -> roi 설정
    roi = gray_img[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None
    # canny: edge 검출, weak edge의 경우 strong edge 주변부인지 판단
    edges = cv.Canny(roi, 50, 150, apertureSize=3)
    min_line_length = max(8, min(roi.shape) // 5)
    # Hough 직선 검출
    # HoughLinesP = HoughLines + Probabilistic(확률적)
    # rho = x*cos(theta) + y*sin(theta) (극좌표계 직선의방정식 파생)
    lines = cv.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(10, min(roi.shape) // 8),
        minLineLength=min_line_length,
        maxLineGap=max(4, min(roi.shape) // 20),
    )
    if lines is None:
        return None

    best_candidate = None
    best_score = float("-inf")
    roi_center = np.array([roi.shape[1] / 2, roi.shape[0] / 2])
    detected_lines = lines.reshape(-1, 4)

    for index, line_a in enumerate(detected_lines):
        for line_b in detected_lines[index + 1 :]:
            point = LineIntersection(line_a, line_b)  # 교차점
            if point is None:
                continue
            if not (0 <= point[0] < roi.shape[1] and 0 <= point[1] < roi.shape[0]):
                continue  # 교차점이 roi 밖으로 나간 경우
            # 두 점 사이 거리(유클리드 거리) np.linalg.norm()
            length_a = np.linalg.norm(line_a[2:4] - line_a[0:2])
            length_b = np.linalg.norm(line_b[2:4] - line_b[0:2])
            # center로부터의 거리
            distance_from_center = np.linalg.norm(point - roi_center)

            score = length_a + length_b - 0.5 * distance_from_center
            if score > best_score:
                best_score = score
                best_candidate = point

    if best_candidate is None:
        return None
    return tuple(np.rint(best_candidate).astype(int))


def _orientation_from_arms(point, line_a, line_b):
    arm_vectors = []
    for line in (line_a, line_b):
        endpoints = (
            np.array([line[0], line[1]], dtype=np.float32),
            np.array([line[2], line[3]], dtype=np.float32),
        )
        far_endpoint = max(
            endpoints,
            key=lambda endpoint: float(np.linalg.norm(endpoint - point)),
        )
        arm_vectors.append(far_endpoint - point)

    directions = set()
    for vector in arm_vectors:
        dx = float(vector[0])
        dy = float(vector[1])
        if abs(dx) >= abs(dy):
            directions.add("right" if dx >= 0.0 else "left")
        else:
            directions.add("down" if dy >= 0.0 else "up")

    if directions == {"right", "down"}:
        return L_ORIENTATION_TOP_LEFT
    if directions == {"left", "down"}:
        return L_ORIENTATION_TOP_RIGHT
    if directions == {"right", "up"}:
        return L_ORIENTATION_BOTTOM_LEFT
    if directions == {"left", "up"}:
        return L_ORIENTATION_BOTTOM_RIGHT
    return L_ORIENTATION_UNKNOWN


def FindLOrientation(gray_img, bbox):
    x1, y1, x2, y2 = bbox
    roi = gray_img[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
        return None, L_ORIENTATION_UNKNOWN

    edges = cv.Canny(roi, 50, 150, apertureSize=3)
    min_line_length = max(8, min(roi.shape) // 5)
    lines = cv.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(10, min(roi.shape) // 8),
        minLineLength=min_line_length,
        maxLineGap=max(4, min(roi.shape) // 20),
    )
    if lines is None:
        return None, L_ORIENTATION_UNKNOWN

    detected_lines = lines.reshape(-1, 4)
    if len(detected_lines) > 6:
        detected_lines = sorted(
            detected_lines,
            key=lambda line: float(
                np.linalg.norm(
                    np.array([line[2] - line[0], line[3] - line[1]], dtype=np.float32)
                )
            ),
            reverse=True,
        )[:6]

    best_score = float("-inf")
    best_candidate = None
    best_line_a = None
    best_line_b = None

    for index, line_a in enumerate(detected_lines):
        vector_a = np.array([line_a[2] - line_a[0], line_a[3] - line_a[1]], dtype=np.float32)
        length_a = float(np.linalg.norm(vector_a))
        if length_a < 1e-6:
            continue

        for line_b in detected_lines[index + 1 :]:
            vector_b = np.array([line_b[2] - line_b[0], line_b[3] - line_b[1]], dtype=np.float32)
            length_b = float(np.linalg.norm(vector_b))
            if length_b < 1e-6:
                continue

            point = LineIntersection(line_a, line_b)
            if point is None:
                continue
            point = np.asarray(point, dtype=np.float32)
            if not (0 <= point[0] < roi.shape[1] and 0 <= point[1] < roi.shape[0]):
                continue

            score = length_a + length_b
            if score > best_score:
                best_score = score
                best_candidate = point
                best_line_a = line_a
                best_line_b = line_b

    if best_candidate is None:
        return None, L_ORIENTATION_UNKNOWN

    local_point = tuple(np.rint(best_candidate).astype(int))
    global_point = (x1 + local_point[0], y1 + local_point[1])
    orientation = _orientation_from_arms(best_candidate, best_line_a, best_line_b)
    return global_point, orientation
