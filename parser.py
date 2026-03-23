from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np


HEADER_PREFIX = "<BBffB"
ELEMENT_CLASSES = {
    0: ("uint8", np.uint8),
    1: ("uint16", np.uint16),
    3: ("uint32", np.uint32),
    5: ("float32", np.float32),
    6: ("float64", np.float64),
    7: ("int8", np.int8),
    8: ("int16", np.int16),
    9: ("int32", np.int32),
}
BYTES_PER_ELEMENT = {
    "uint8": 1,
    "uint16": 2,
    "uint32": 4,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "int16": 2,
    "int32": 4,
}
SUPPORTED_ELEMENT_CLASSES = ", ".join(ELEMENT_CLASSES[code][0] for code in sorted(ELEMENT_CLASSES))
INTERACTION_TYPE_BBOX = 0
INTERACTION_TYPE_POINT = 1
MAX_PLANAR_EDGE = 1024
MAX_DEPTH = 50


class ParserError(ValueError):
    pass


@dataclass(frozen=True)
class SamRequest:
    element_class_code: int
    element_class_name: str
    dtype: np.dtype
    has_intensity_range: bool
    intensity_min: float
    intensity_max: float
    interaction_type: str
    shape_x: int
    shape_y: int
    shape_z: int
    image: np.ndarray
    bbox: tuple[int, int, int, int] | None = None
    point: tuple[int, int] | None = None


def _read_struct(fmt: str, payload: bytes, offset: int) -> tuple[tuple, int]:
    size = struct.calcsize(fmt)
    end = offset + size
    if end > len(payload):
        raise ParserError("Request body is truncated.")
    return struct.unpack(fmt, payload[offset:end]), end


def parse_request(payload: bytes) -> SamRequest:
    if not payload:
        raise ParserError("Request body is empty.")

    (element_class_code, has_intensity_range_raw, intensity_min, intensity_max, interaction_type_raw), offset = _read_struct(
        HEADER_PREFIX,
        payload,
        0,
    )

    if element_class_code not in ELEMENT_CLASSES:
        raise ParserError(
            f"Unsupported element class code {element_class_code}. Supported codes: {SUPPORTED_ELEMENT_CLASSES}."
        )
    element_class_name, dtype = ELEMENT_CLASSES[element_class_code]
    has_intensity_range = bool(has_intensity_range_raw)

    bbox = None
    point = None
    if interaction_type_raw == INTERACTION_TYPE_BBOX:
        (x0, y0, x1, y1), offset = _read_struct("<iiii", payload, offset)
        bbox = (x0, y0, x1, y1)
        interaction_type = "bbox"
    elif interaction_type_raw == INTERACTION_TYPE_POINT:
        (x, y), offset = _read_struct("<ii", payload, offset)
        point = (x, y)
        interaction_type = "point"
    else:
        raise ParserError(f"Unsupported interaction type {interaction_type_raw}.")

    (shape_x, shape_y, shape_z), offset = _read_struct("<iii", payload, offset)
    _validate_shape(shape_x, shape_y, shape_z)

    expected_payload_bytes = shape_x * shape_y * shape_z * BYTES_PER_ELEMENT[element_class_name]
    raw_image = payload[offset:]
    if len(raw_image) != expected_payload_bytes:
        raise ParserError(
            f"Image payload length mismatch. Expected {expected_payload_bytes} bytes, got {len(raw_image)}."
        )

    if element_class_name in {"float32", "float64"} and not has_intensity_range:
        raise ParserError("Float data requires an explicit intensity range.")

    image = np.frombuffer(raw_image, dtype=dtype).reshape((shape_x, shape_y, shape_z), order="C")
    _validate_prompt(interaction_type, bbox, point, shape_x, shape_y)

    return SamRequest(
        element_class_code=element_class_code,
        element_class_name=element_class_name,
        dtype=np.dtype(dtype),
        has_intensity_range=has_intensity_range,
        intensity_min=float(intensity_min),
        intensity_max=float(intensity_max),
        interaction_type=interaction_type,
        shape_x=shape_x,
        shape_y=shape_y,
        shape_z=shape_z,
        image=image,
        bbox=bbox,
        point=point,
    )


def _validate_shape(shape_x: int, shape_y: int, shape_z: int) -> None:
    if shape_x <= 0 or shape_y <= 0 or shape_z <= 0:
        raise ParserError(f"Invalid shape ({shape_x}, {shape_y}, {shape_z}). Dimensions must be positive.")
    if shape_x != shape_y:
        raise ParserError(f"Planar dimensions must be square, got ({shape_x}, {shape_y}).")
    if shape_x > MAX_PLANAR_EDGE:
        raise ParserError(f"Planar dimensions must be <= {MAX_PLANAR_EDGE}, got {shape_x}.")
    if shape_z > MAX_DEPTH:
        raise ParserError(f"Depth must be <= {MAX_DEPTH}, got {shape_z}.")


def _validate_prompt(
    interaction_type: str,
    bbox: tuple[int, int, int, int] | None,
    point: tuple[int, int] | None,
    shape_x: int,
    shape_y: int,
) -> None:
    if interaction_type == "bbox":
        assert bbox is not None
        x0, y0, x1, y1 = bbox
        if not (0 <= x0 <= x1 < shape_x and 0 <= y0 <= y1 < shape_y):
            raise ParserError(
                f"Bounding box {bbox} is outside the valid planar region 0..{shape_x - 1}, 0..{shape_y - 1}."
            )
    elif interaction_type == "point":
        assert point is not None
        x, y = point
        if not (0 <= x < shape_x and 0 <= y < shape_y):
            raise ParserError(
                f"Point {point} is outside the valid planar region 0..{shape_x - 1}, 0..{shape_y - 1}."
            )


def mask_to_bytes(mask: np.ndarray) -> bytes:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8, copy=False)
    return np.ascontiguousarray(mask).tobytes(order="C")
