import cv2
import numpy as np
import supervision as sv
from ultralytics import RTDETR
from config import MODEL_NAME, DEVICE

model = RTDETR(MODEL_NAME)
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

def draw_count(frame: np.ndarray, count: int) -> np.ndarray:
    cv2.putText(frame, f"Odamlar soni: {count}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    return frame

def annotate_frame(frame: np.ndarray, detections) -> np.ndarray:
    labels = [f"#{t_id}" for t_id in detections.tracker_id]
    ann1 = box_annotator.annotate(scene=frame.copy(), detections=detections)
    ann2 = label_annotator.annotate(scene=ann1, detections=detections, labels=labels)
    return draw_count(ann2, len(detections))

def update_tracker(detections, tracker, unique_ids: set):
    tracked = tracker.update_with_detections(detections[detections.class_id == 0])
    unique_ids.update(tracked.tracker_id)
    return tracked

def process_frame(frame: np.ndarray, tracker, unique_ids: set) -> np.ndarray:
    results = model(frame, device=DEVICE)[0]
    detections = sv.Detections.from_ultralytics(results)
    tracked_dets = update_tracker(detections, tracker, unique_ids)
    return annotate_frame(frame, tracked_dets)

def process_video_file(input_path: str, output_path: str) -> int:
    tracker = sv.ByteTrack()
    unique_ids = set()
    sv.process_video(input_path, output_path, lambda f, i: process_frame(f, tracker, unique_ids))
    return len(unique_ids)
