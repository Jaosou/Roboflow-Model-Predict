# 1. Import the InferencePipeline library96
from inference import InferencePipeline
import cv2
import time

import time

yawn_count = 0
close_count = 0

start_time = 0

def get_drowsiness_level(yawn_count, close_count):
    score = yawn_count * 2 + close_count * 1  # ปรับน้ำหนักได้
    
    if score == 0:
        return "ปกติ (0)"
    elif score <= 3:
        return "ง่วงเล็กน้อย (1)"
    elif score <= 6:
        return "ง่วงระดับกลาง (2)"
    else:
        return "ง่วงมาก! (3)"

def my_sink(result, video_frame):
    if result.get("label_visualization"): # Display an image from the workflow response
        cv2.imshow("Workflow Image", result["line_counter_visualization"].numpy_image)
        cv2.waitKey(1)
    # Do something with the predictions of each frame
    result_predictions = result.get("predictions", [])
    
    for cls, conf in zip(result_predictions['class_name'], result_predictions['confidence']):
        if cls == "Yawn" and conf > 0.6:
            print("ํYawn")
            
    print(f"Predictions: {result_predictions}")
    
    # time.sleep(2)


# 2. Initialize a pipeline object
pipeline = InferencePipeline.init_with_workflow(
    api_key="kUt60HjkaOt8HG2iWeIm",
    workspace_name="drowess-detection",
    workflow_id="custom-workflow",
    video_reference=0, # Path to video, device id (int, usually 0 for built in webcams), or RTSP stream url
    max_fps=0.5,
    on_prediction=my_sink
)

# 3. Start the pipeline and wait for it to finish
pipeline.start()
pipeline.join()
