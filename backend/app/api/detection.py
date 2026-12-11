import cv2 
import numpy as np
import base64

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.detector import detect_plates
from app.services.ocr import recognize_plate
from app.services.image_processor import annonate_image

router=APIRouter()

@router.post("/detect/image")
async def detect_image(file:UploadFile=File(...)):
    #confirm if the uploaded file is an image first
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Pload upload a valid image file"
        )
    #reading the uploaded image
    contents=await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty"
        )

    #convert image bytes into an OpenCV image
    image_array=np.frombuffer(contents,np.uint8)
    image=cv2.imdecode(image_array,cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not process image"
        )

    #run the yolo detections
    detections=detect_plates(image)
    height,width=image.shape[:2]
    recognized_plates=[]

    for detection in detections:
        x1,y1,x2,y2=detection["coordinates"]
        #comvert the cordinates to integers
        x1,y1,x2,y2=map(int,(x1,y1,x2,y2))

        #keep the cordinates within the boundaries of the image
        x1=max(0,min(x1,width))
        x2=max(0,min(x2,width))
        y1=max(0,min(y1,height))
        y2=max(0,min(y2,height))

        #crop the detected plate
        plate_crop=image[y1:y2,x1:x2]

        if plate_crop.size==0:
            continue

        #Recognize characters using EasyOCR
        ocr_results=recognize_plate(plate_crop)

        #Combine our recognized text
        plate_number="".join(
            item["text"] for item in ocr_results
        ).strip()

        recognized_plates.append({
            "plate_number":plate_number,
            "detection_confidence":detection["confidence"],
            "ocr_results":ocr_results,
            "coordinates":[x1,y1,x2,y2]
        })
    annonated_image=annonate_image(image, recognized_plates)

    success, encoded_image=cv2.imencode(".jpg",annonated_image)
    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the annonated image"
        )

    # convert the jpeg bytes into Base64
    image_base64=base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return {
        "filename":file.filename,
        "total_detections":len(detections),
        "recognized_plated":recognized_plates,
        "annonated_image":f"data:image/jpeg;base64,{image_base64}"
    }