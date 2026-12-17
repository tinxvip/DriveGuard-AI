"""Localhost REST and MJPEG adapter for one MonitoringService."""
import argparse
import asyncio
import logging
import sqlite3
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .api.contracts import HealthResponse, HistoryResponse, StatusResponse
from .api.streaming import MEDIA_TYPE, LatestJpeg
from .services.monitoring import MonitoringPhase, MonitoringService
from .warnings.monitoring import CapturedFrame

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Runtime:
    monitoring: MonitoringService
    stream: LatestJpeg
    stopping: asyncio.Lock


def _media_error(phase: MonitoringPhase) -> HTTPException:
    if phase in (MonitoringPhase.IDLE, MonitoringPhase.STOPPING):
        return HTTPException(409, "Monitoring is stopped or stopping")
    return HTTPException(503, "Camera frame unavailable")


def create_app(service_factory: Callable[[], MonitoringService] = MonitoringService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        service = service_factory()
        stopping = asyncio.Lock()

        def live_frame() -> CapturedFrame | None:
            if stopping.locked() or service.status().phase is not MonitoringPhase.RUNNING:
                return None
            return service.latest_frame()

        stream = LatestJpeg(live_frame)
        application.state.runtime = _Runtime(service, stream, stopping)
        encoder = asyncio.create_task(stream.run(), name="driveguard-mjpeg")
        try:
            yield
        finally:
            stream.close()
            try:
                if not await run_in_threadpool(service.close):
                    _logger.error("Monitoring shutdown incomplete; camera ownership safeguards remain active")
            finally:
                await encoder

    application = FastAPI(title="DriveGuard AI", lifespan=lifespan, docs_url=None, redoc_url=None)

    @application.get("/api/health")
    async def health(request: Request) -> HealthResponse:
        runtime: _Runtime = request.app.state.runtime
        state = runtime.monitoring.status()
        return HealthResponse(monitoring_phase=state.phase, persistence=state.persistence)

    @application.post("/api/monitoring/start", responses={202: {"model": StatusResponse}})
    async def start(request: Request, response: Response) -> StatusResponse:
        runtime: _Runtime = request.app.state.runtime
        if runtime.stopping.locked():
            raise HTTPException(409, "Monitoring is stopping")
        started = runtime.monitoring.start()
        state = runtime.monitoring.status()
        if state.phase is MonitoringPhase.ERROR:
            raise HTTPException(503, state.error or "Monitoring unavailable")
        if started:
            runtime.stream.invalidate()
            response.status_code = 202
        elif state.phase not in (MonitoringPhase.STARTING, MonitoringPhase.RUNNING):
            raise HTTPException(409, "Monitoring cannot start in its current phase")
        return StatusResponse.from_status(state)

    @application.post("/api/monitoring/stop", responses={202: {"model": StatusResponse}})
    async def stop(request: Request, response: Response) -> StatusResponse:
        runtime: _Runtime = request.app.state.runtime
        if runtime.stopping.locked():
            response.status_code = 202
            return StatusResponse.from_status(runtime.monitoring.status())
        async with runtime.stopping:
            runtime.stream.invalidate()
            stopped = await run_in_threadpool(runtime.monitoring.stop)
            state = runtime.monitoring.status()
            if state.phase is MonitoringPhase.ERROR:
                raise HTTPException(503, state.error or "Monitoring unavailable")
            if not stopped:
                response.status_code = 202
            return StatusResponse.from_status(state)

    @application.post("/api/monitoring/calibrate", status_code=202)
    async def calibrate(request: Request) -> StatusResponse:
        runtime: _Runtime = request.app.state.runtime
        if runtime.stopping.locked():
            raise HTTPException(409, "Monitoring is stopping")
        accepted = runtime.monitoring.request_calibration()
        state = runtime.monitoring.status()
        if not accepted:
            if state.phase is MonitoringPhase.ERROR:
                raise HTTPException(503, state.error or "Monitoring unavailable")
            raise HTTPException(409, "Start monitoring before requesting calibration")
        return StatusResponse.from_status(state)

    @application.get("/api/monitoring/status")
    async def status(request: Request) -> StatusResponse:
        runtime: _Runtime = request.app.state.runtime
        return StatusResponse.from_status(runtime.monitoring.status())

    @application.get("/api/events")
    def history(request: Request, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> HistoryResponse:
        runtime: _Runtime = request.app.state.runtime
        try:
            events = runtime.monitoring.list_recent_events(limit)
        except (sqlite3.Error, OSError) as error:
            raise HTTPException(503, "Event history unavailable") from error
        return HistoryResponse(items=events)

    @application.get("/api/video/stream", response_class=StreamingResponse,
                     responses={200: {"content": {MEDIA_TYPE: {}}}})
    async def video(request: Request) -> StreamingResponse:
        runtime: _Runtime = request.app.state.runtime
        phase = runtime.monitoring.status().phase
        if runtime.stopping.locked():
            raise _media_error(MonitoringPhase.STOPPING)
        if phase is not MonitoringPhase.RUNNING or runtime.monitoring.latest_frame() is None:
            raise _media_error(phase)
        first = await runtime.stream.first_frame()
        phase = runtime.monitoring.status().phase
        if runtime.stopping.locked():
            raise _media_error(MonitoringPhase.STOPPING)
        if first is None or phase is not MonitoringPhase.RUNNING:
            raise _media_error(phase)
        return StreamingResponse(runtime.stream.parts(first), media_type=MEDIA_TYPE,
                                 headers={"Cache-Control": "no-store"})

    return application


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", action="store_true", help="enable the M04 offline warning sound")
    args = parser.parse_args()
    application = create_app(partial(MonitoringService, audio_enabled=True)) if args.audio else app
    uvicorn.run(application, host="127.0.0.1", port=8000, workers=1, ws="none", timeout_graceful_shutdown=8)


if __name__ == "__main__":
    main()
