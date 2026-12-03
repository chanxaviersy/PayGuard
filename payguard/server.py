"""FastAPI application factory for the PayGuard scoring service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from payguard.api import router, set_detector
from payguard.pipeline import Detector
from payguard.policy import Policy

ARTIFACT_DIR = "artifacts"
MODEL_FILE = "model.joblib"


def load_detector(artifact_dir: str = ARTIFACT_DIR) -> Detector | None:
    """Load a persisted detector if the artefacts exist."""
    from pathlib import Path

    from payguard.model import load_model

    path = Path(artifact_dir) / MODEL_FILE
    if not path.exists():
        return None
    bundle = load_model(path)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    metadata = bundle.get("metadata", {}) if isinstance(bundle, dict) else {}
    policy = Policy(
        block_threshold=float(metadata.get("block_threshold", Policy().block_threshold)),
        challenge_threshold=float(
            metadata.get("challenge_threshold", Policy().challenge_threshold)
        ),
        review_threshold=float(metadata.get("review_threshold", Policy().review_threshold)),
    )
    return Detector(
        model=model,
        policy=policy,
        feature_names=list(metadata.get("feature_names", [])) or None,
        scaler=metadata.get("scaler"),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained model on startup when artefacts are available."""
    artifact_dir = getattr(app.state, "artifact_dir", ARTIFACT_DIR)
    if not artifact_dir:
        yield
        return
    detector = load_detector(artifact_dir)
    if detector is not None:
        set_detector(detector)
        app.state.detector = detector
    yield


def create_app(artifact_dir: str | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        artifact_dir: Directory holding ``model.joblib``. When omitted the
            default ``artifacts`` directory is used. Pass an empty path to
            start without loading a model.
    """
    app = FastAPI(
        title="PayGuard",
        version="1.0.0",
        description=(
            "Real-time payment fraud detection. Scores transactions against a "
            "trained classifier and returns a risk tier with an explicit "
            "operational decision."
        ),
        lifespan=lifespan,
    )
    app.state.artifact_dir = artifact_dir if artifact_dir is not None else ARTIFACT_DIR
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api/v1")

    @app.get("/health", tags=["system"])
    def health() -> dict[str, object]:
        """Liveness probe reporting whether a model is loaded."""
        detector = getattr(app.state, "detector", None)
        return {
            "status": "ok",
            "service": "PayGuard",
            "model_loaded": detector is not None,
        }

    return app


app = create_app()
