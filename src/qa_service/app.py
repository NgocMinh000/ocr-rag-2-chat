"""qa (Service 2): phân tích câu hỏi, truy hồi + rerank trên Qdrant, gọi LLM, kiểm tra trích dẫn.

Đã có: /v1/retrieve (bước 4). /v1/answer ở bước 5 (docs/SERVICES.md mục 5.2, 6).
qa không có dữ liệu riêng và không ghi Qdrant.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException

from service_common import install_health, install_request_id, probe, setup_logging
from service_contracts import RetrieveRequest, RetrieveResult

from .retrieval import Retriever
from .settings import Settings

SERVICE = "qa"


def load_retriever(settings: Settings, logger) -> Retriever:
    """Nạp BGE-M3 trên CPU (embed câu hỏi) và reranker (GPU nếu cấu hình); torch chỉ được import ở đây."""
    from ocr_index import IndexConfig

    config = IndexConfig(model_dir=settings.embed_dir, qdrant_url=settings.qdrant_url, collection=settings.collection)
    embedder = config.embedder("cpu", threads=settings.search_threads)
    reranker = None
    if settings.rerank:
        from .rerank import Reranker
        reranker = Reranker(settings.rerank_dir, device=settings.rerank_device)
        reranker.score("khởi động", ["khởi động"])  # warm-up CUDA để câu hỏi đầu không chậm
    logger.info("models loaded: embedder=%s reranker=%s", embedder.details(), reranker and reranker.details())
    return Retriever(embedder=embedder, store=config.store(), reranker=reranker, rerank_text_kind=settings.rerank_text)


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None, retriever: Retriever | None = None) -> FastAPI:
    """retriever: dùng sẵn (test); mặc định nạp model nền lúc khởi động."""
    logger = setup_logging(SERVICE)
    state = {"retriever": retriever, "error": None}
    load_lock = asyncio.Lock()
    work_slot = asyncio.Semaphore(1)  # một truy vấn một lúc: embed CPU và rerank GPU không tranh nhau

    async def get_retriever() -> Retriever:
        if state["retriever"] is None:
            async with load_lock:
                if state["retriever"] is None:
                    try:
                        state["retriever"] = await asyncio.to_thread(load_retriever, settings, logger)
                        state["error"] = None
                    except Exception as exc:
                        state["error"] = f"{type(exc).__name__}: {exc}"[:500]
                        logger.error("cannot load models: %s", state["error"])
                        raise HTTPException(503, f"Search unavailable: {state['error']}")
        return state["retriever"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = http or httpx.AsyncClient()
        app.state.http = client
        preload = asyncio.create_task(get_retriever())
        preload.add_done_callback(lambda t: t.cancelled() or t.exception())  # lỗi đã ghi vào state
        try:
            yield
        finally:
            preload.cancel()
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat qa", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        # LLM không bắt buộc cho ready: /v1/retrieve vẫn chạy khi LLM tắt.
        result = {"qdrant": await probe(app.state.http, f"{settings.qdrant_url}/readyz"),
                  "models": {"ok": state["retriever"] is not None, "error": state["error"]},
                  "llm": await probe(app.state.http, f"{settings.llm_url}/models")}
        if state["retriever"] is not None and result["qdrant"]["ok"]:
            try:
                result["collection"] = await asyncio.to_thread(state["retriever"].check_collection)
            except Exception as exc:
                result["collection"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        else:
            result["collection"] = {"ok": False, "error": "chưa kiểm tra (Qdrant hoặc model chưa sẵn sàng)"}
        return result

    install_health(app, SERVICE, checks, required=("qdrant", "models", "collection"))

    @app.post("/v1/retrieve", response_model=RetrieveResult)
    async def retrieve(body: RetrieveRequest):
        """Truy hồi (+ rerank) không gọi LLM; dùng để debug và đánh giá."""
        retriever = await get_retriever()
        try:
            async with work_slot:
                found = await asyncio.to_thread(retriever.retrieve, body.query, limit=body.limit,
                                                candidates=max(settings.candidates, body.limit), mode=body.mode,
                                                rerank=body.rerank, document_ids=body.document_ids)
        except Exception as exc:
            logger.exception("retrieve failed")
            raise HTTPException(503, f"Search failed: {type(exc).__name__}: {str(exc)[:300]}")
        took = sum(found.timing_ms.values())
        return RetrieveResult(query=body.query, results=found.sources, took_ms=round(took, 1),
                              timing_ms=found.timing_ms, top_rerank=found.top_rerank)

    return app
