import os
import cv2
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
import supervision as sv

def main():
    load_dotenv()
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("Error: ROBOFLOW_API_KEY not found in .env")
        return

    print("Connecting to Roboflow Inference API...")
    CLIENT = InferenceHTTPClient(
        api_url="https://detect.roboflow.com",
        api_key=api_key
    )

    image_path = "test_image.jpg"
    if not os.path.exists(image_path):
        print(f"Error: Could not find image at {image_path}")
        return

    print(f"Running raw inference on {image_path}...")
    try:
        result = CLIENT.infer(image_path, model_id="parking-lot-availability/8")
    except Exception as e:
        print(f"Inference error: {e}")
        return

    predictions = result.get("predictions", [])
    print(f"Received {len(predictions)} raw predictions.")
    
    # Parse detections
    detections = sv.Detections.from_inference(result)
    
    # Filter by confidence > 0.40
    detections = detections[detections.confidence > 0.40]
    
    # Render boxes
    image = cv2.imread(image_path)
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(
        text_scale=0.45,
        text_thickness=1,
        text_padding=3
    )
    
    class_names = detections.data['class_name']
    labels = [
        f"{name} {conf:.0%}"
        for name, conf in zip(class_names, detections.confidence)
    ]
    
    annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    
    output_path = "roboflow_output_raw.jpg"
    cv2.imwrite(output_path, annotated)
    print(f"Saved raw detections visualization to {output_path}")

if __name__ == "__main__":
    main()
