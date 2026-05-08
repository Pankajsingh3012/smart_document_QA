from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.documents import router as documents_router
from app.core.config import get_settings

settings = get_settings()
static_dir = Path(__file__).parent / "static"

app = FastAPI(
    title=settings.project_name,
    description="Upload PDFs or DOCX files, process them asynchronously, and ask grounded questions.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router)

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/demo", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(static_dir / "demo.html")


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}
