from fastapi import FastAPI
from fastapi import Request
from fastapi import UploadFile
from fastapi import File

from fastapi.responses import HTMLResponse

from fastapi.staticfiles import StaticFiles

from fastapi.templating import Jinja2Templates

import shutil
import os

from detector import detect_deepfake

from time import time

app = FastAPI()


app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


templates = Jinja2Templates(directory="templates")


os.makedirs("static/uploads", exist_ok=True)

os.makedirs("static/outputs", exist_ok=True)



@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )



@app.post("/upload")
async def upload_video(
    request: Request,
    video: UploadFile = File(...)
):

    timestamp = str(int(time()))

    input_filename = f"input_{timestamp}.mp4"

    output_filename = f"output_{timestamp}.mp4"

    input_path = os.path.join(
        "static/uploads",
        input_filename
    )

    output_path = os.path.join(
        "static/outputs",
        output_filename
    )


    with open(input_path, "wb") as buffer:

        shutil.copyfileobj(
            video.file,
            buffer
        )

    # Run AI Detection
    score = detect_deepfake(
        input_path,
        output_path
    )

 
    if score > 30:

        result = "FAKE VIDEO DETECTED"

    else:

        result = "REAL VIDEO"

    return templates.TemplateResponse(
    request=request,
    name="result.html",
    context={
        "score": score,
        "result": result,
        "video_path": "/" + output_path
    }
)