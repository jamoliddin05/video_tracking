import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from config import SUPPORTED_EXTENSIONS
from vision import process_video_file

app = FastAPI()

from typing import Optional

def check_file(f: UploadFile) -> Optional[str]:
    if not f.filename: return "No file uploaded."
    if not any(f.filename.lower().endswith(e) for e in SUPPORTED_EXTENSIONS): return "Unsupported file extension."
    return None

def create_temp_file() -> str:
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    return path

def save_upload(file: UploadFile, path: str):
    with open(path, "wb") as buffer: shutil.copyfileobj(file.file, buffer)

def log_people_count(count: int):
    print(f"odam {count}ta" if count > 0 else "odam yo'q")

def remove_temp_files(p1: str, p2: str):
    for p in (p1, p2):
        if os.path.exists(p): os.remove(p)

def schedule_and_process(bg: BackgroundTasks, file: UploadFile, i_p: str, o_p: str):
    bg.add_task(remove_temp_files, i_p, o_p)
    save_upload(file, i_p)
    log_people_count(process_video_file(i_p, o_p))
    return FileResponse(o_p, media_type="video/mp4", filename=f"processed_{file.filename}")

@app.post("/process_video")
async def process_video_endpoint(bg: BackgroundTasks, file: UploadFile = File(...)):
    if error := check_file(file): return {"error": error}
    return schedule_and_process(bg, file, create_temp_file(), create_temp_file())
