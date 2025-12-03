from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, ORJSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.rag.pipeline import rag_answer


class AskRequest(BaseModel):
    query: str
    top_k: int | None = None
    use_rerank: bool | None = None


app = FastAPI(title="RAG Soru-Cevap Botu")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).resolve().parent.parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=FileResponse)
async def root_page() -> Any:
    index_path = static_dir / "index.html"
    return FileResponse(index_path)


@app.post("/api/ask", response_class=ORJSONResponse)
async def api_ask(req: AskRequest) -> Dict[str, Any]:
    top_k = req.top_k or config.DEFAULT_TOP_K
    use_rerank = req.use_rerank if req.use_rerank is not None else config.ENABLE_RERANKER

    result = rag_answer(
        query=req.query,
        top_k=top_k,
        use_rerank=use_rerank,
    )
    return result


