"""``/health``: liveness, readiness and statistics.

``/health/live`` never touches a dependency (container orchestrators restart the process
when it fails). ``/health/ready`` returns 503 while a dependency is down, so a load
balancer stops sending traffic without restarting the process.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.dependencies import get_health_service
from app.api.schemas.health import Liveness, ReadinessOut, StatsOut
from app.services.health.service import HealthService

router = APIRouter(prefix="/health", tags=["Health"])

Health = Annotated[HealthService, Depends(get_health_service)]


@router.get("/live", response_model=Liveness, summary="Process is up")
def live() -> Liveness:
    """Always 200 while the process serves requests."""
    return Liveness()


@router.get(
    "/ready",
    response_model=ReadinessOut,
    summary="Ready to serve searches",
    responses={503: {"model": ReadinessOut, "description": "A dependency is down."}},
)
def ready(health: Health) -> JSONResponse:
    """200 when both vector indexes answer, 503 otherwise."""
    readiness = health.readiness()
    body = ReadinessOut.from_domain(readiness).model_dump()
    return JSONResponse(body, status_code=200 if readiness.ready else 503)


@router.get("/stats", response_model=StatsOut, summary="Catalogue statistics")
def stats(health: Health) -> StatsOut:
    """Vectors per index, photos on disk, and the loaded models."""
    return StatsOut.from_domain(health.stats())
