import cv2 as cv
import numpy as np
from openvino import Core
from robot_vision.line_intersection import FindLOrientation


class Detector:
    def __init__(
        self,
        model_path: str,
        device_name: str = "AUTO",
        intersection_nms_iou_threshold: float = 0.85,
        intersection_nms_ios_threshold: float = 0.75,
        intersection_nms_center_distance_ratio: float = 0.30,
    ):
        if not 0.0 <= intersection_nms_ios_threshold <= 1.0:
            raise ValueError("intersection_nms_ios_threshold must be between 0 and 1")
        if not 0.0 <= intersection_nms_center_distance_ratio <= 1.0:
            raise ValueError(
                "intersection_nms_center_distance_ratio must be between 0 and 1"
            )
        self.core = Core()
        self.model = self.core.read_model(model=model_path)
        self.compiled_model = self.core.compile_model(
            model=self.model, device_name=device_name
        )
        self.intersection_nms_iou_threshold = intersection_nms_iou_threshold
        self.intersection_nms_ios_threshold = intersection_nms_ios_threshold
        self.intersection_nms_center_distance_ratio = (
            intersection_nms_center_distance_ratio
        )

        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)
        _, _, self.h, self.w = self.input_layer.shape

        self.model = self.core.read_model(model=model_path)

        self.class_names = {
            0: "Ball",
            1: "Robot",
            2: "L-Line",
            3: "T-Line",
            4: "X-Line",
            5: "Goalpost",
        }

        self.conf_thresholds = {0: 0.57, 1: 0.65, 2: 0.42, 3: 0.45, 4: 0.45, 5: 0.99}
        self.detections = []
        self.intersections = []

    def preprocess(self, padded_bgr: np.ndarray):
        # 그레이스케일
        gray = cv.cvtColor(padded_bgr, cv.COLOR_BGR2GRAY)

        # NCHW 변환 (1, 1, 640, 640)
        expanded_img = np.expand_dims(gray, axis=-1)
        tensor = expanded_img.transpose(2, 0, 1).astype(np.float32) / 255.0

        return np.expand_dims(tensor, axis=0), gray

    def _deduplicate_intersections(self, candidates, *, include_bbox=False):
        if not candidates:
            return []

        kept = []
        ordered = sorted(
            candidates,
            key=lambda candidate: candidate["confidence"],
            reverse=True,
        )

        for candidate in ordered:
            x1, y1, x2, y2 = candidate["bbox"]
            candidate_w = x2 - x1
            candidate_h = y2 - y1
            candidate_area = candidate_w * candidate_h
            is_duplicate = False

            for existing in kept:
                if candidate["class_id"] != existing["class_id"]:
                    continue

                ex1, ey1, ex2, ey2 = existing["bbox"]
                existing_w = ex2 - ex1
                existing_h = ey2 - ey1
                overlap_x1 = max(x1, ex1)
                overlap_y1 = max(y1, ey1)
                overlap_x2 = min(x2, ex2)
                overlap_y2 = min(y2, ey2)
                overlap_w = max(0, overlap_x2 - overlap_x1)
                overlap_h = max(0, overlap_y2 - overlap_y1)
                overlap_area = overlap_w * overlap_h
                existing_area = existing_w * existing_h
                union_area = candidate_area + existing_area - overlap_area
                iou = overlap_area / union_area if union_area > 0 else 0.0
                smaller_area = min(candidate_area, existing_area)
                ios = overlap_area / smaller_area if smaller_area > 0 else 0.0
                shorter_side = min(candidate_w, candidate_h, existing_w, existing_h)
                center_dx = (x1 + x2 - ex1 - ex2) / 2.0
                center_dy = (y1 + y2 - ey1 - ey2) / 2.0
                center_distance_squared = center_dx * center_dx + center_dy * center_dy
                center_limit = (
                    self.intersection_nms_center_distance_ratio * shorter_side
                )

                # iou or (ios and center distance)
                if iou >= self.intersection_nms_iou_threshold or (
                    overlap_area > 0
                    and ios >= self.intersection_nms_ios_threshold
                    and center_distance_squared <= center_limit * center_limit
                ):
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(candidate)

        if include_bbox:
            return kept
        return [
            {
                "class_id": candidate["class_id"],
                "point": candidate["point"],
                "confidence": candidate["confidence"],
            }
            for candidate in kept
        ]

    @staticmethod
    def _draw_detection(display_img, detection):
        x1, y1, x2, y2 = detection["bbox"]
        class_id = detection["class_id"]
        confidence = detection["confidence"]
        cv.rectangle(display_img, (x1, y1), (x2, y2), (255, 255, 255), 2)
        label = f"Class ID:{class_id} ({confidence:.2f})"
        if class_id == 2:
            label += f" ori:{detection.get('orientation', 0)}"
        cv.putText(
            display_img,
            label,
            (x1, max(15, y1 - 10)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    def postprocess(
        self, results: np.ndarray, display_img: np.ndarray, conf_threshold=0.3
    ):
        """
        Shape가 (1, 300, 6)인 모델의 출력을 시각화합니다.
        6개의 요소: [x1, y1, x2, y2, confidence, class_id]
        """
        # Batch 차원을 제거하여 (300, 6) 배열로 만듦
        predictions = results[0]

        self.detections = []
        intersection_candidates = []
        best_ball_detection = None
        # analysis_img = display_img

        for pred in predictions:
            x1, y1, x2, y2, conf, class_id = pred

            # 신뢰도(Confidence) 필터링
            threshold = self.conf_thresholds.get(class_id, conf_threshold)

            # 개별 신뢰도 조건 검사
            if conf > threshold:
                if x2 <= 1.0 and y2 <= 1.0:
                    x1 *= self.w
                    x2 *= self.w
                    y1 *= self.h
                    y2 *= self.h

                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                class_id = int(class_id)
                x1 = max(0, min(x1, display_img.shape[1] - 1))
                y1 = max(0, min(y1, display_img.shape[0] - 1))
                x2 = max(0, min(x2, display_img.shape[1]))
                y2 = max(0, min(y2, display_img.shape[0]))
                if x2 <= x1 or y2 <= y1:  # 박스 유효성 검사
                    continue

                if class_id in (2, 3, 4):  # L, T, X 인식한 경우 해당 부분 교차점 분석
                    match class_id:
                        case 2:
                            analyzed = FindLOrientation(
                                display_img,
                                (x1, y1, x2, y2),
                            )
                            point, orientation = analyzed
                            if point is None:
                                point = ((x1 + x2) // 2, int(y1 + (y2 - y1) * 0.2))
                                orientation = 0
                        case 3:
                            point = ((x1 + x2) // 2, y1)
                            orientation = 0
                        case _:
                            point = ((x1 + x2) // 2, (y1 + y2) // 2)
                            orientation = 0
                    intersection_candidates.append(
                        {
                            "class_id": class_id,
                            "point": point,
                            "confidence": float(conf),
                            "bbox": (x1, y1, x2, y2),
                            "orientation": orientation,
                        }
                    )
                else:
                    detection = {
                        "class_id": class_id,
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(conf),
                    }
                    self.detections.append(detection)
                    if class_id == 0 and (
                        best_ball_detection is None
                        or detection["confidence"] > best_ball_detection["confidence"]
                    ):
                        best_ball_detection = detection

        for detection in self.detections:
            if detection["class_id"] != 0:
                self._draw_detection(display_img, detection)

        kept_intersections = self._deduplicate_intersections(
            intersection_candidates, include_bbox=True
        )
        for intersection in kept_intersections:
            self._draw_detection(display_img, intersection)
        self.intersections = [
            {
                "class_id": intersection["class_id"],
                "point": intersection["point"],
                "confidence": intersection["confidence"],
                "orientation": intersection.get("orientation", 0),
            }
            for intersection in kept_intersections
        ]
        for intersection in self.intersections:
            point = intersection["point"]
            cv.circle(display_img, point, 6, (0, 0, 0), -1)
            cv.circle(display_img, point, 3, (255, 255, 255), -1)

        if best_ball_detection is not None:
            self.detections = [
                detection
                for detection in self.detections
                if detection["class_id"] != 0 or detection is best_ball_detection
            ]
            self._draw_detection(display_img, best_ball_detection)

        return display_img

    def predict(self, img: np.ndarray):
        # 1. 전처리
        input_tensor, display_img = self.preprocess(img)
        # 2. 추론
        results = self.compiled_model([input_tensor])[self.output_layer]
        # 3. 후처리 및 시각화
        display_img = self.postprocess(results, display_img)

        return results, display_img
