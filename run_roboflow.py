import os
import cv2
import argparse
import numpy as np
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
import supervision as sv


def refine_detections(detections, image_shape, image_bgr):
    """
    Multi-stage refinement pipeline to eliminate false-positive 'Empty' detections
    that land on roads, walkways, sidewalks, grass, or image edges.

    Stages:
      0. Edge-margin exclusion — remove detections near image borders
      1. Car-anchored size + aspect-ratio filter
      2. Parking-row Y-alignment — empty spots must share a Y-band with cars
      3. Proximity filter — empty spots must be near at least one car
      4. Surface color filter — reject detections on grass/dirt (non-asphalt)
    """
    if len(detections) == 0:
        return detections

    img_h, img_w = image_shape[:2]

    class_names = detections.data['class_name']
    car_mask = np.array([c.lower() == 'car' for c in class_names])
    empty_mask = ~car_mask

    car_detections = detections[car_mask]
    empty_detections = detections[empty_mask]

    if len(car_detections) == 0 or len(empty_detections) == 0:
        return detections

    # ===== Stage 0: Edge-margin exclusion =====
    margin_x = img_w * 0.02
    margin_y = img_h * 0.02

    empty_cx = (empty_detections.xyxy[:, 0] + empty_detections.xyxy[:, 2]) / 2
    empty_cy = (empty_detections.xyxy[:, 1] + empty_detections.xyxy[:, 3]) / 2

    edge_ok = (
        (empty_cx > margin_x) & (empty_cx < img_w - margin_x) &
        (empty_cy > margin_y) & (empty_cy < img_h - margin_y)
    )

    # ===== Stage 1: Car-anchored size + aspect-ratio filter =====
    car_areas = car_detections.area
    car_median_area = np.median(car_areas)

    car_widths = car_detections.xyxy[:, 2] - car_detections.xyxy[:, 0]
    car_heights = car_detections.xyxy[:, 3] - car_detections.xyxy[:, 1]
    car_ratios = car_widths / np.maximum(car_heights, 1)
    car_median_ratio = np.median(car_ratios)
    car_ratio_std = np.std(car_ratios)

    empty_areas = empty_detections.area
    empty_widths = empty_detections.xyxy[:, 2] - empty_detections.xyxy[:, 0]
    empty_heights = empty_detections.xyxy[:, 3] - empty_detections.xyxy[:, 1]
    empty_ratios = empty_widths / np.maximum(empty_heights, 1)

    area_lower = car_median_area * 0.4
    area_upper = car_median_area * 1.8
    area_ok = (empty_areas >= area_lower) & (empty_areas <= area_upper)

    ratio_lower = max(car_median_ratio - 2.0 * max(car_ratio_std, 0.1), 0.15)
    ratio_upper = car_median_ratio + 2.0 * max(car_ratio_std, 0.1)
    ratio_ok = (empty_ratios >= ratio_lower) & (empty_ratios <= ratio_upper)

    size_ok = area_ok & ratio_ok

    # ===== Stage 2: Parking-row Y-alignment =====
    car_cy = (car_detections.xyxy[:, 1] + car_detections.xyxy[:, 3]) / 2
    car_median_h = np.median(car_heights)
    row_tolerance = car_median_h * 1.8

    dy_to_cars = np.abs(empty_cy[:, None] - car_cy[None, :])
    min_dy = dy_to_cars.min(axis=1)
    row_ok = min_dy <= row_tolerance

    # ===== Stage 3: Proximity filter =====
    car_cx = (car_detections.xyxy[:, 0] + car_detections.xyxy[:, 2]) / 2

    dx = empty_cx[:, None] - car_cx[None, :]
    dy = empty_cy[:, None] - car_cy[None, :]
    dists = np.sqrt(dx ** 2 + dy ** 2)
    min_dist = dists.min(axis=1)

    car_diag = np.sqrt(car_widths ** 2 + car_heights ** 2)
    max_dist = np.median(car_diag) * 4.0
    proximity_ok = min_dist <= max_dist

    # ===== Stage 4: Surface color filter (grass/dirt rejection) =====
    # Asphalt is gray (low saturation in HSV). Grass/dirt has higher saturation
    # and a greenish or brownish hue. We sample pixels inside each Empty box
    # and reject boxes where the surface looks like vegetation or soil.
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    surface_ok = np.ones(len(empty_detections), dtype=bool)

    for i in range(len(empty_detections)):
        x1, y1, x2, y2 = empty_detections.xyxy[i].astype(int)
        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        if x2 <= x1 or y2 <= y1:
            surface_ok[i] = False
            continue

        # Sample the center 60% of the box to avoid edge effects
        cx_pad = int((x2 - x1) * 0.2)
        cy_pad = int((y2 - y1) * 0.2)
        roi = image_hsv[y1 + cy_pad:y2 - cy_pad, x1 + cx_pad:x2 - cx_pad]

        if roi.size == 0:
            continue

        avg_h = np.mean(roi[:, :, 0])  # Hue (0-180 in OpenCV)
        avg_s = np.mean(roi[:, :, 1])  # Saturation (0-255)
        avg_v = np.mean(roi[:, :, 2])  # Value/brightness (0-255)

        # Grass detection: hue in green range (30-85) AND saturation > 40
        is_grass = (30 <= avg_h <= 85) and (avg_s > 40)
        # Brown/dirt: hue in orange-brown range (10-30) AND saturation > 50
        is_dirt = (10 <= avg_h <= 30) and (avg_s > 50)
        # Very dark regions (shadows under trees, etc.)
        is_too_dark = avg_v < 40

        if is_grass or is_dirt or is_too_dark:
            surface_ok[i] = False

    # ===== Combine all filters =====
    keep_empty = edge_ok & size_ok & row_ok & proximity_ok & surface_ok
    filtered_empty = empty_detections[keep_empty]

    total_removed = int(np.sum(~keep_empty))
    print(f"  [Refine] Cars: {len(car_detections)} (kept all)")
    print(f"  [Refine] Empty: {len(empty_detections)} -> {len(filtered_empty)} "
          f"(removed {total_removed} false positives)")
    print(f"    Edge filter removed:      {int(np.sum(~edge_ok))}")
    print(f"    Size filter removed:      {int(np.sum(edge_ok & ~size_ok))}")
    print(f"    Row-align removed:        {int(np.sum(edge_ok & size_ok & ~row_ok))}")
    print(f"    Proximity removed:        {int(np.sum(edge_ok & size_ok & row_ok & ~proximity_ok))}")
    s4_mask = edge_ok & size_ok & row_ok & proximity_ok & ~surface_ok
    print(f"    Surface color removed:    {int(np.sum(s4_mask))}")


    return sv.Detections.merge([car_detections, filtered_empty])


def main():
    parser = argparse.ArgumentParser(
        description="Roboflow Parking Lot Detection — Refined Algorithm"
    )
    parser.add_argument("--image", default="test_image.jpg", help="Path to input image")
    parser.add_argument("--output", default="roboflow_output_boxes.jpg", help="Path to output image")
    parser.add_argument("--confidence", type=float, default=0.55,
                        help="Confidence threshold (default 0.55)")
    parser.add_argument("--iou", type=float, default=0.40,
                        help="IoU threshold for NMS (default 0.40)")
    args = parser.parse_args()

    # ---- Load env ----
    load_dotenv()
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("Error: ROBOFLOW_API_KEY not found in .env")
        return

    # ---- Inference ----
    print("Connecting to Roboflow Inference API...")
    CLIENT = InferenceHTTPClient(
        api_url="https://detect.roboflow.com",
        api_key=api_key
    )

    image_path = args.image
    if not os.path.exists(image_path):
        print(f"Error: Could not find image at {image_path}")
        return

    print(f"Running inference on {image_path}...")
    print(f"  Confidence={args.confidence}, IoU={args.iou}")

    try:
        result = CLIENT.infer(image_path, model_id="parking-lot-availability/8")
    except Exception as e:
        print(f"Inference error: {e}")
        return

    predictions = result.get("predictions", [])
    print(f"Received {len(predictions)} raw predictions.")

    # ---- Post-processing pipeline ----
    detections = sv.Detections.from_inference(result)

    # Step 1: Confidence threshold
    detections = detections[detections.confidence > args.confidence]
    print(f"After confidence filter (>{args.confidence}): {len(detections)}")

    # Step 2: Non-Maximum Suppression (tighter IoU = less overlap allowed)
    detections = detections.with_nms(threshold=args.iou)
    print(f"After NMS (IoU<{args.iou}): {len(detections)}")

    # Step 3: Smart refinement — car-anchored size + row-alignment + proximity
    print("Running smart refinement...")
    image = cv2.imread(image_path)
    detections = refine_detections(detections, image.shape, image)

    total = len(detections)
    class_names = detections.data['class_name']
    n_cars = int(np.sum([c.lower() == 'car' for c in class_names]))
    n_empty = total - n_cars
    print(f"\n=== FINAL RESULT ===")
    print(f"  Total valid detections: {total}")
    print(f"  Occupied (Car):         {n_cars}")
    print(f"  Empty:                  {n_empty}")

    # ---- Visualization ----
    print("\nDrawing annotated image...")

    # Color-code: Green for Empty, Red for Car (occupied)
    colors = []
    for name in class_names:
        if name.lower() == 'empty':
            colors.append(sv.Color(0, 200, 0))    # Green
        else:
            colors.append(sv.Color(0, 0, 220))    # Red

    color_lookup = sv.ColorLookup.INDEX

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(
        text_scale=0.45,
        text_thickness=1,
        text_padding=3,
    )

    labels = [
        f"{name} {conf:.0%}"
        for name, conf in zip(class_names, detections.confidence)
    ]

    annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    cv2.imwrite(args.output, annotated)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
