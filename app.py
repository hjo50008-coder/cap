import io
from collections import Counter
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def load_model(model_path: str = "yolov8n.pt") -> YOLO:
    """Load and cache a pretrained YOLOv8 model."""
    return YOLO(model_path)


def preprocess_image(uploaded_file: Any, max_size: int = 960) -> np.ndarray:
    """Decode an uploaded image and resize while keeping aspect ratio."""
    image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    frame = np.array(image)

    h, w = frame.shape[:2]
    scale = min(max_size / max(h, w), 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return frame


def run_detection(model: YOLO, image_rgb: np.ndarray) -> List[Dict[str, Any]]:
    """Run YOLOv8 inference on CPU and return parsed detections."""
    results = model.predict(source=image_rgb, device="cpu", verbose=False)
    result = results[0]

    detections: List[Dict[str, Any]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label = model.names.get(cls_id, str(cls_id))
            detections.append(
                {
                    "label": label,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                }
            )

    return detections


def draw_boxes(image_rgb: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and labels directly on image."""
    canvas = image_rgb.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        label_text = f"{d['label']} {d['confidence']:.2f}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 8, top + th + 8), (0, 200, 0), -1)
        cv2.putText(
            canvas,
            label_text,
            (x1 + 4, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


def display_results(detections: List[Dict[str, Any]], result_image: np.ndarray) -> None:
    """Render result image, object counts, and detailed detection list."""
    st.subheader("탐지 결과 이미지")
    st.image(result_image, caption="객체 탐지 결과", use_container_width=True)

    st.subheader("객체 개수 통계")
    counts = Counter(d["label"] for d in detections)
    if counts:
        for label, count in sorted(counts.items()):
            st.write(f"- {label}: {count}")
    else:
        st.write("탐지된 객체가 없습니다.")

    st.subheader("객체 리스트 (클래스 / 신뢰도)")
    if detections:
        for idx, d in enumerate(detections, start=1):
            st.write(f"{idx}. {d['label']} ({d['confidence']:.2%})")
    else:
        st.write("표시할 탐지 결과가 없습니다.")


def main() -> None:
    st.set_page_config(page_title="모바일 이미지 객체 탐지", layout="centered")
    st.title("모바일 이미지 객체 탐지 앱 (YOLOv8)")
    st.write(
        "스마트폰/PC 카메라 촬영 또는 이미지 업로드 후, "
        "CPU 환경에서 객체를 탐지합니다."
    )

    st.markdown("### 입력")
    camera_file = st.camera_input("카메라로 촬영")
    uploaded_file = st.file_uploader("이미지 업로드", type=["jpg", "jpeg", "png", "webp"])

    selected_file = camera_file if camera_file is not None else uploaded_file

    if selected_file is not None:
        image_rgb = preprocess_image(selected_file)
        st.image(image_rgb, caption="입력 이미지", use_container_width=True)

        if st.button("분석 시작", type="primary"):
            with st.spinner("모델 로드 및 객체 탐지 중..."):
                model = load_model("yolov8n.pt")
                detections = run_detection(model, image_rgb)
                result_image = draw_boxes(image_rgb, detections)
            display_results(detections, result_image)
    else:
        st.info("카메라 촬영 또는 이미지 업로드를 먼저 진행해 주세요.")


if __name__ == "__main__":
    main()
