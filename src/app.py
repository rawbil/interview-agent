from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.encoders import jsonable_encoder
import uvicorn, aiofiles, csv
from pathlib import Path
from src import llm_pipeline
from pydantic import BaseModel
from typing import Annotated
from uuid import uuid4


app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory=TEMPLATES_DIR)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/upload")
async def upload_file(request: Request, pdf_file: Annotated[UploadFile, File()]):
    base_folder = STATIC_DIR / "docs"
    base_folder.mkdir(parents=True, exist_ok=True)
    
    unique_name = f"{uuid4()}.pdf"

    pdf_filename = base_folder / unique_name

    async with aiofiles.open(pdf_filename, "wb") as f:
        await f.write(await pdf_file.read())

    return JSONResponse(
        {
            "msg": "file uploaded successfully",
            "filename": pdf_file.filename,
            "file_path": str(pdf_filename),
            "file_url": f"/static/docs/{pdf_file.filename}",
        },
        status_code=201,
    )

# Upload CSV file with questions and answers
def get_csv(file_path):
    answer_chain, quizes = llm_pipeline(file_path)
    
    base_folder = STATIC_DIR / "output"
    base_folder.mkdir(parents=True, exist_ok=True)

    output_file = base_folder / f"{Path(file_path).stem}_QA.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["Question", "Answer"]) # header row
        
        for quiz in quizes:
            print("Question: \n", quiz)
            answer = answer_chain.invoke(quiz)
            print("Answer: \n", answer.content)
            
            # Save to CSV file
            
            csv_writer.writerow([quiz, answer.content])

    return STATIC_DIR / f"{Path(file_path).stem}_QA.csv"

@app.post("/analyze")
async def generate_answer(request: Request, pdf_filename: Annotated[str, Form()]):
    try:
        output_file = get_csv(pdf_filename)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        raise HTTPException(status_code=500, detail="Analysis failed unexpectedly")

    return JSONResponse({"output_file": output_file})

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
