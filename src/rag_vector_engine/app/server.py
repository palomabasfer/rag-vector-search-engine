"""HTTP layer of the app: a thin FastAPI wrapper around `AppService`."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import load_config
from .service import METHODS, AppError, AppService

STATIC = Path(__file__).parent / "static"
REPOSITORY = "https://github.com/palomabasfer/rag-vector-search-engine"


class SearchRequest(BaseModel):
    query: str = Field(max_length=1000)
    k: int = 10
    example: Optional[int] = None


class GraphRequest(BaseModel):
    query: str = Field(max_length=1000)
    ef: int = 20
    example: Optional[int] = None


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)
    k: int = 5


def create_app(root: Path | str, config_path: Path | str | None = None, embedder=None) -> FastAPI:
    root = Path(root).resolve()
    config = load_config(config_path or root / "configs" / "benchmark.yaml")
    service = AppService(config, root, embedder)
    app = FastAPI(
        title="VectorLens", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json"
    )

    @app.middleware("http")
    async def revalidate_assets(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(AppError)
    async def bad_request(_, error: AppError):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/api/meta")
    def meta():
        return {"methods": METHODS, "repository": REPOSITORY}

    @app.get("/api/results")
    def results():
        return service.results()

    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/examples")
    def examples():
        return {"items": service.examples()}

    @app.post("/api/search")
    def search(request: SearchRequest):
        return service.search(request.query, request.k, request.example)

    @app.post("/api/graph")
    def graph(request: GraphRequest):
        return service.graph(request.query, request.ef, request.example)

    @app.get("/api/background")
    def background():
        return service.background()

    @app.post("/api/ask")
    def ask(request: AskRequest):
        return service.ask(request.question, request.k)

    @app.get("/api/document/{index}")
    def document(index: int):
        return service.document(index)

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app
