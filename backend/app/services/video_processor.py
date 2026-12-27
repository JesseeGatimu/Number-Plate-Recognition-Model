import cv2
from pathlib import Path

from app.services.detector import detect_plates
from app.services.ocr import recognize_plate
from app.services.image_processor import annonate_image

def process_video(input_path,output_path,frame_interval=5):
    video=cv2.VideoCapture(str(input_path))

    if not video.isOpened():
        raise ValueError("Could not open the uploaded video")

    fps=video.get(cv2.CAP_PROP_FPS)
    width=int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps<=0:
        fps=25

    if width<=0 or height<=0:
        raise ValueError("Invalid video dimensions")

    fourcc=cv2.VideoWriter_fourcc(*"mp4v")

    output=cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width,height)
    )

    if not output.isOpened():
        video.release()
        raise ValueError("Could not create the output video")

    frame_count=0
    processed_frames=0
    all_recognized_plates=[]

    while True:
        success,frame=video.read()
        if not success:
            break

        frame_count+=1

        if frame_count%frame_interval !=0:
            output.write(frame)
            continue

        detections=detect_plates(frame)
        recognized_plates=[]

        for detection in detections:
            x1,y1,x2,y2=map(int,detection["coordinates"])

            x1=max(0,min(x1,width))
            x2=max(0,min(x2,width))
            y1=max(0,min(y1,height))
            y2=max(0,min(y2,height))

            plate_crop=frame[y1:y2,x1:x2]

            if plate_crop.size==0:
                continue

            ocr_results=recognize_plate(plate_crop)
            plate_number="".join(
                item["text"] for item in ocr_results
            ).strip()

            recognized_plates.append({
                "plate_number":plate_number,
                "coordinates":[x1,y1,x2,y2],
                "detection_confidence":detection["confidence"]
            })

            if plate_number:
                all_recognized_plates.append(plate_number)

        annonated_frame=annonate_image(
            frame,
            recognized_plates
        )
        output.write(annonated_frame)
        processed_frames+=1
    video.release()
    output.release()

    return {
        "total_frames":frame_count,
        "processed_frames":processed_frames,
        "recognized_plates":list(set(all_recognized_plates)),
        "output_path":str(output_path)
    }
