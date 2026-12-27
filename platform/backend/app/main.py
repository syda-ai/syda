import os
from dotenv import load_dotenv

load_dotenv(override=True)
load_dotenv("backend/.env", override=True)

from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware

from .database import init_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title="Syda Platform API",
    version="0.1.0",
    lifespan=lifespan,
)

from .frame_guard import FrameGuardMiddleware

origins_env = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
allowed_origins = [origin.strip() for origin in origins_env.split(",") if origin.strip()]

app.add_middleware(FrameGuardMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins if allowed_origins != ["*"] else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from .api import agent_router, auth_router, conversations_router, documents_router, generation_router, scenarios_router, settings_router
from .api.auth import require_authenticated
from .api.connections import router as connections_router
from .api import v1, tokens

app.include_router(connections_router, prefix="/api")
# Token management is cookie-only: a token can't create or list tokens.
app.include_router(tokens.router, prefix="/api", dependencies=[Depends(require_authenticated)])
# The Studio API: personal access tokens only (see app/api/v1.py).
app.include_router(v1.router, prefix="/api")


@app.get("/api/v1/openapi.json", include_in_schema=False)
def studio_api_openapi():
    """Public: the Studio API's own OpenAPI document (no data in it)."""
    return v1.openapi_document(app)

app.include_router(auth_router, prefix="/api")
app.include_router(auth_router)

app.include_router(conversations_router, prefix="/api", dependencies=[Depends(require_authenticated)])
app.include_router(agent_router, prefix="/api", dependencies=[Depends(require_authenticated)])
app.include_router(documents_router, prefix="/api", dependencies=[Depends(require_authenticated)])
app.include_router(generation_router, prefix="/api", dependencies=[Depends(require_authenticated)])
app.include_router(scenarios_router, prefix="/api", dependencies=[Depends(require_authenticated)])
app.include_router(settings_router, prefix="/api", dependencies=[Depends(require_authenticated)])

# Also include directly for direct REST API callers without /api prefix
app.include_router(conversations_router, dependencies=[Depends(require_authenticated)])
app.include_router(agent_router, dependencies=[Depends(require_authenticated)])
app.include_router(documents_router, dependencies=[Depends(require_authenticated)])
app.include_router(generation_router, dependencies=[Depends(require_authenticated)])
app.include_router(scenarios_router, dependencies=[Depends(require_authenticated)])
app.include_router(settings_router, dependencies=[Depends(require_authenticated)])

# Extensions add their own routes under /api (see app/extensions.py).
from . import extensions

extensions.include_routers(app, require_authenticated)


@app.get("/api/features", dependencies=[Depends(require_authenticated)])
def features():
    """Features added by installed extensions, so the UI can show or hide them."""
    loaded = extensions.registry()
    return {"features": sorted(loaded.features), "extensions": list(loaded.names)}


@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "syda-platform-api",
    }
