from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from snoop_dog.registry import load_dogmodel
from snoop_dog.main import predict_breeds
from fastapi.staticfiles import StaticFiles


app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS: Allow requests from the frontend app
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://canine-classifier.pessi.info",
        "http://localhost:8501",  # Local development
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.state.model = load_dogmodel()

@app.get("/")
def index():
    return {"status": "ok"}

@app.post('/upload_image')
async def receive_image(img: UploadFile=File(...)):
    model = app.state.model
    image = img.file
    result = predict_breeds(model, image)
    return result
