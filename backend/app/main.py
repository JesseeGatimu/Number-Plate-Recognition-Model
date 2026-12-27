from fastapi import FastAPI 
from fastapi.staticfiles import StaticFiles
from app.api.detection import router as detection_router
from app.api.video import router as video_router

app=FastAPI(
    title="An AI lincense recognition model",
    description="An Number plate recognition model API built using FastAPI",
    version="1.0.0",
)

app.include_router(detection_router)
app.include_router(video_router)

app.mount(
    "/videos",
    StaticFiles(directory="outputs"),
    name="videos"
)

@app.get("/")
def home():
    return {
        "message":"Our lincese plate recogntion model",
        "status":"running"
    }