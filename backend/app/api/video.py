import uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.video_processor import process_video

router=APIRouter()
OUTPUT_DIR=Path(__file__).resolve().parents[2]/"outputs"
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

@router.post("/detect/video")
async def detect_video(file:UploadFile=File(...)):
    if not file.filename or Path(file.filename).suffix.lower() not in {
        ".mp4",".avi",".mov",".mkv"
    }:
        raise HTTPException(
            status_code=400,
            detail="Please upload a supported video file."
        )
    contents= await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded video is empty"
        )
    input_path=OUTPUT_DIR/f"{uuid.uuid4().hex}_input{Path(file.filename).suffix.lower()}"
    output_path=OUTPUT_DIR/f"{uuid.uuid4().hex}_processed.mp4"

    try:
        input_path.write_bytes(contents)

        result=process_video(
            input_path,
            output_path,
            frame_interval=5
        )
        return {
            "filename":file.filename,
            "total_frames":result["total_frames"],
            "processed_frames":result["processed_frames"],
            "recognized_plates":result["recognized_plates"],
            "processed_video":f"/videos/{output_path.name}"
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed:{str(error)}"
        )

    finally:
        if input_path.exists():
            input_path.unlink()
