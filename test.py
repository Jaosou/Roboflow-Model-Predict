# 1. Import the InferencePipeline library
from inference import InferencePipeline
import cv2
import time

# =========================
#     VARIABLES
# =========================
yawn_count = 0
close_count = 0

start_time = time.time()   # เริ่มจับเวลา 1 นาที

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


# =========================
#     SINK FUNCTION
# =========================
def my_sink(result, video_frame):
    global yawn_count, close_count, start_time

    # แสดงภาพถ้ามี
    if result.get("label_visualization"):
        cv2.imshow("Workflow Image", result["line_counter_visualization"].numpy_image)
        cv2.waitKey(1)

    # ดึงผลลัพธ์การตรวจจับ
    result_predictions = result.get("predictions", {})

    classes = result_predictions['class_name']
    confs = result_predictions.confidence
    print(classes)
    print(confs)

    # ตรวจจับ Yawn และ Closed Eye
    if classes is not None and confs is not None:
        for cls, conf in zip(classes, confs):

            if cls == "Yawn" and conf > 0.6:
                yawn_count += 1
                print("Detected: Yawn")

            if cls == "Closed_Eye" and conf > 0.6:
                close_count += 1
                print("Detected: Closed Eye")
    else:
        print("No predictions received")

    # คำนวณระดับความง่วง
    level = get_drowsiness_level(yawn_count, close_count)

    print(f"\nYawn = {yawn_count}, Closed = {close_count}")
    print(f"ระดับความง่วง: {level}")

    # =========================
    #     RESET ทุก 1 นาที
    # =========================
    elapsed = time.time() - start_time
    if elapsed >= 60:
        print("\n===== ครบ 1 นาที → รีเซ็ตค่า yawn/close =====\n")
        yawn_count = 0
        close_count = 0
        start_time = time.time()


    # แสดงผลอื่นๆ
    print(f"Predictions: {result_predictions}")


# =========================
# 2. Initialize Pipeline
# =========================
pipeline = InferencePipeline.init_with_workflow(
    api_key="kUt60HjkaOt8HG2iWeIm",
    workspace_name="drowess-detection",
    workflow_id="custom-workflow",
    video_reference=0,
    max_fps=0.5,
    on_prediction=my_sink
)

# 3. Start pipeline
pipeline.start()
pipeline.join()