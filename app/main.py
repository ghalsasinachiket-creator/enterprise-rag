"""FastAPI service.

    uvicorn app.main:app --reload

Endpoints
    GET  /health        liveness, no auth
    POST /auth/token    exchange demo credentials for a JWT
    GET  /me            who the token says you are
    POST /search        access-filtered retrieval + cross-encoder re-ranking (no LLM)
    POST /query         full RAG: rewrite, retrieve, re-rank, answer with verified page citations

Note: embedded Qdrant (local mode) locks its folder, so stop the server before running the ingestion CLI,
or switch to a Qdrant server by setting QDRANT_URL.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .auth import AuthError, Principal, create_token, decode_token
from .config import Settings, get_settings
from .generation.pipeline import LLMUnavailable, RagPipeline
from .llm import GeminiClient, LLMClient
from .retrieval.service import Retriever, build_retriever
from .users import authenticate

log = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)


# ---- request / response models ---------------------------------------------- #
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class MeResponse(BaseModel):
    username: str
    role: str
    departments: list[str]
    clearance: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    departments: list[str] | None = Field(default=None, description="Narrow to these departments (never widens access)")
    date_from: int | None = Field(default=None, description="YYYYMMDD")
    date_to: int | None = Field(default=None, description="YYYYMMDD")


class SearchResult(BaseModel):
    rank: int
    score: float
    source: str
    page: int | None
    department: str
    access_tier: str
    text: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(min_length=1, max_length=2000)


class QueryRequest(SearchRequest):
    history: list[Turn] | None = Field(default=None, max_length=10, description="Earlier turns, for follow-up questions")
    debug: bool = False


class CitationOut(BaseModel):
    source: str
    page: int | None
    location: str
    department: str
    access_tier: str
    quote: str


class QueryResponse(BaseModel):
    status: str
    answer: str
    citations: list[CitationOut]
    abstain_reason: str | None
    rewritten_query: str
    usage: dict
    retrieved: list[dict] | None = None


# ---- app factory --------------------------------------------------------------- #
def create_app(retriever: Retriever | None = None, settings: Settings | None = None,
               llm: LLMClient | None = None, rewrite_llm: LLMClient | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = app.state.settings = settings or get_settings()
        owns_retriever = retriever is None
        app.state.retriever = retriever or build_retriever(cfg)

        answer_llm, rw_llm = llm, rewrite_llm or llm
        if answer_llm is None and cfg.gemini_api_key is not None:
            key = cfg.gemini_api_key.get_secret_value()
            answer_llm = GeminiClient(key, cfg.llm_model)
            rw_llm = GeminiClient(key, cfg.rewrite_model or cfg.llm_model, retries=1)  # fail fast, then fall back
        app.state.pipeline = (RagPipeline(app.state.retriever, answer_llm, rw_llm, min_score=cfg.min_rerank_score,
                                          rewrite_enabled=cfg.rewrite_enabled) if answer_llm else None)
        yield
        if owns_retriever:
            app.state.retriever.store.close()

    app = FastAPI(title="Enterprise RAG", version="0.3.0", lifespan=lifespan)

    def get_principal(request: Request,
                      creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Principal:
        if creds is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token",
                                headers={"WWW-Authenticate": "Bearer"})
        try:
            return decode_token(creds.credentials, request.app.state.settings)
        except AuthError:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                                headers={"WWW-Authenticate": "Bearer"}) from None

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/auth/token", response_model=TokenResponse)
    def login(body: LoginRequest, request: Request) -> TokenResponse:
        principal = authenticate(body.username, body.password)
        if principal is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
        s: Settings = request.app.state.settings
        return TokenResponse(access_token=create_token(principal, s), expires_in=s.jwt_expire_minutes * 60)

    @app.get("/me", response_model=MeResponse)
    def me(principal: Principal = Depends(get_principal)) -> MeResponse:
        return MeResponse(username=principal.username, role=principal.role,
                          departments=list(principal.departments), clearance=principal.clearance)

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request,
               principal: Principal = Depends(get_principal)) -> SearchResponse:
        ranked = request.app.state.retriever.retrieve(
            body.query, principal, departments=body.departments,
            date_from=body.date_from, date_to=body.date_to, top_k=body.top_k)
        results = [
            SearchResult(rank=i, score=r.score, source=r.hit.metadata["source"],
                         page=r.hit.metadata.get("page_number"), department=r.hit.metadata["department"],
                         access_tier=r.hit.metadata["access_tier"], text=r.hit.text)
            for i, r in enumerate(ranked, start=1)]
        log.info("search user=%s results=%d", principal.username, len(results))
        return SearchResponse(query=body.query, results=results)

    @app.post("/query", response_model=QueryResponse, response_model_exclude_none=False)
    def query(body: QueryRequest, request: Request,
              principal: Principal = Depends(get_principal)) -> QueryResponse:
        pipeline: RagPipeline | None = request.app.state.pipeline
        if pipeline is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No LLM is configured (set GEMINI_API_KEY)")
        try:
            res = pipeline.answer(
                body.query, principal, history=[(t.role, t.text) for t in body.history or []],
                departments=body.departments, date_from=body.date_from, date_to=body.date_to, top_k=body.top_k)
        except LLMUnavailable:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The language model is temporarily unavailable") from None
        log.info("query user=%s status=%s reason=%s", principal.username, res.status, res.abstain_reason)
        return QueryResponse(
            status=res.status, answer=res.answer,
            citations=[CitationOut(source=c.source, page=c.page, location=c.location, department=c.department,
                                   access_tier=c.access_tier, quote=c.quote) for c in res.citations],
            abstain_reason=res.abstain_reason, rewritten_query=res.rewritten_query, usage=res.usage,
            retrieved=res.retrieved if body.debug else None)

    return app


app = create_app()
