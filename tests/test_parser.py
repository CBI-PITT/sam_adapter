from __future__ import annotations

import struct
import unittest

import numpy as np

from sam_adaper.parser import ParserError, parse_request


class ParserTest(unittest.TestCase):
    def test_parse_point_request(self) -> None:
        image = np.arange(4 * 4 * 2, dtype=np.uint8)
        payload = bytearray()
        payload.extend(struct.pack("<BBffB", 0, 0, 0.0, 0.0, 1))
        payload.extend(struct.pack("<ii", 1, 2))
        payload.extend(struct.pack("<iii", 4, 4, 2))
        payload.extend(image.tobytes())

        request = parse_request(bytes(payload))

        self.assertEqual(request.interaction_type, "point")
        self.assertEqual(request.point, (1, 2))
        self.assertEqual(request.image.shape, (4, 4, 2))

    def test_reject_rgb(self) -> None:
        payload = bytearray()
        payload.extend(struct.pack("<BBffB", 2, 0, 0.0, 0.0, 1))
        payload.extend(struct.pack("<ii", 1, 2))
        payload.extend(struct.pack("<iii", 4, 4, 1))
        payload.extend(bytes(4 * 4 * 3))

        with self.assertRaises(ParserError):
            parse_request(bytes(payload))


if __name__ == "__main__":
    unittest.main()
