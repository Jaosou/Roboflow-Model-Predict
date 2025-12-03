# 1. Import the InferencePipeline library
from inference import InferencePipeline
import cv2
import time
from playsound import playsound
import threading

# =========================
#     VARIABLES
# =========================
yawn_count = 0
close_count = 0

start_time = time.time()   # เริ่มจับเวลา 1 นาที

def play_alarm():
    playsound("sound/sound_alert.mp3")

def get_drowsiness_level(yawn_count, close_count):
    score = yawn_count * 2 + close_count * 1  # ปรับน้ำหนักได้
    
    if score == 0:
        return "ปกติ (0)"
    elif score <= 3:
        return "ง่วงเล็กน้อย (1)"
    elif score <= 6:
        return "ง่วงระดับกลาง (2)"
    else:
        threading.Thread(target=play_alarm).start()
        return "ง่วงมาก! (3)"


# =========================
#     SINK FUNCTION
# =========================
def my_sink(result, video_frame):
    video_frame = result.get("label_visualization").numpy_image
    # print(result)
    """
    result: อาจเป็น dict predictions หรือ Detections object
    video_frame: ภาพ frame ปัจจุบัน
    """
    global yawn_count, close_count, start_time

    # -------------------------
    # แปลง Detections → dict predictions ถ้าจำเป็น
    # -------------------------
    if hasattr(result, "boxes"):  # ตรวจสอบว่าเป็น Detections object
        if len(result) == 0:
            print("No detections")
            return
        result_predictions = result.get("predictions", {})
    elif isinstance(result, dict):
        result_predictions = result.get("predictions", {})
    else:
        print("Unknown result type")
        return

    # -------------------------
    # ตรวจสอบว่า predictions มีข้อมูล
    # -------------------------
    classes = result_predictions['class_name']
    confs = result_predictions.confidence
    
    print(classes)
    print(confs)

    # if not classes:
    #     print("No predictions received")
    #     return

    # -------------------------
    # วาด bounding box และอัปเดต yawn/closed eye
    # -------------------------
    for cls, conf in zip(classes, confs):
        color = (int(255*(1-conf)), 0, int(255*conf))

        cv2.rectangle(video_frame, (0, 50), (100, 200), color, 2)
        cv2.putText(video_frame, f"{cls}:\n {conf:.2f}", (0, 50-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ตรวจจับ Yawn และ Closed Eye
        if cls == "Yawn" and conf > 0.6:
            yawn_count += 1
            print("Detected: Yawn")
        if cls == "Closed_Eye" or cls == "Drowsy eye"   and conf > 0.6:
            close_count += 1
            print("Detected: Closed Eye")

    # -------------------------
    # คำนวณระดับความง่วง
    # -------------------------
    level = get_drowsiness_level(yawn_count, close_count)
    print(f"\nYawn = {yawn_count}, Closed = {close_count}")
    print(f"ระดับความง่วง: {level}")

    # -------------------------
    # รีเซ็ตทุก 1 นาที
    # -------------------------
    elapsed = time.time() - start_time
    if elapsed >= 60:
        print("\n===== ครบ 1 นาที → รีเซ็ตค่า yawn/close =====\n")
        yawn_count = 0
        close_count = 0
        start_time = time.time()

    # -------------------------
    # แสดงภาพ realtime
    # -------------------------
    if video_frame is not None:
        cv2.imshow("Workflow Image", video_frame)
        cv2.waitKey(1)


# =========================
# 2. Initialize Pipeline
# =========================
pipeline = InferencePipeline.init_with_workflow(
    api_key="kUt60HjkaOt8HG2iWeIm",
    workspace_name="drowess-detection",
    workflow_id="custom-workflow",
    video_reference=0,
    max_fps=1,
    on_prediction=my_sink
)

# 3. Start pipeline
pipeline.start()
pipeline.join()
