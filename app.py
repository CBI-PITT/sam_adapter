from __future__ import annotations

import logging
import time

from flask import Flask, Response, jsonify, request

from .config import settings
from .inference import InferenceService
from .model import ModelLoadError
from .parser import ParserError, mask_to_bytes, parse_request


logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
inference_service = InferenceService(settings)


@app.get("/healthz")
def healthz() -> Response:
    payload = {
        "status": "ok",
        "inferenceMode": settings.inference_mode,
        "backend": inference_service.backend,
        "device": settings.device,
        "allowFallback": settings.allow_fallback,
    }
    return jsonify(payload)


@app.post("/predictions/sam2_hiera_b")
def predict_sam2_hiera_b() -> Response:
    started = time.perf_counter()
    try:
        sam_request = parse_request(request.get_data(cache=False))
    except ParserError as exc:
        logger.warning("Rejected malformed SAM request: %s", exc)
        return Response(str(exc), status=422, mimetype="text/plain")

    logger.info(
        "Received SAM request interaction=%s shape=(%d,%d,%d) elementClass=%s intensityRange=%s",
        sam_request.interaction_type,
        sam_request.shape_x,
        sam_request.shape_y,
        sam_request.shape_z,
        sam_request.element_class_name,
        sam_request.has_intensity_range,
    )

    try:
        mask, metadata = inference_service.predict(sam_request)
    except ModelLoadError as exc:
        logger.exception("SAM2 model could not be loaded")
        return Response(str(exc), status=500, mimetype="text/plain")
    except Exception as exc:  # pragma: no cover - exercised in integration only
        logger.exception("Unhandled SAM inference failure")
        return Response(str(exc), status=500, mimetype="text/plain")

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "Completed SAM request backend=%s fallback=%s durationMs=%.1f",
        metadata.backend,
        metadata.used_fallback,
        elapsed_ms,
    )
    return Response(mask_to_bytes(mask), mimetype="application/octet-stream")


if __name__ == "__main__":
    app.run(host=settings.host, port=settings.port, debug=False)
