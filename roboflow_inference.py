from roboflow import Roboflow

def main():
    print("Connecting to Roboflow...")
    # Replace with your actual Roboflow API key
    rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
    
    # Replace with your workspace, project name, and version number
    # For example, to detect parking spaces, you might use a public project from Roboflow Universe
    project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT_NAME")
    model = project.version(1).model
    
    print("Running inference on test_image.jpg...")
    prediction = model.predict("test_image.jpg", confidence=40, overlap=30)
    
    print("Saving output image with predictions...")
    prediction.save("output_bboxes_roboflow.jpg")
    print("Successfully saved output_bboxes_roboflow.jpg")

    # You can also access the JSON predictions directly to see empty vs occupied counts:
    # print(prediction.json())

if __name__ == "__main__":
    main()
