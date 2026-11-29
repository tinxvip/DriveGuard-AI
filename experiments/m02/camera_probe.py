"""Measure repeated webcam acquisition and release without inference."""
import argparse
import json
from time import monotonic, sleep

from camera import BACKENDS, Camera


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=(*BACKENDS, "both"), default="both")
    parser.add_argument("--cycles", type=int, default=5, choices=range(1, 11))
    args = parser.parse_args()
    success = True
    for backend in BACKENDS if args.backend == "both" else (args.backend,):
        for cycle in range(1, args.cycles + 1):
            start = monotonic()
            camera = Camera(args.camera, backend)
            result = {"requested": backend, "cycle": cycle}
            try:
                with camera:
                    frame = camera.next(0)
                    result.update(status="PASS", backend=camera.active_backend, resolution_mode=camera.resolution_mode,
                                  width=frame.pixels.shape[1], height=frame.pixels.shape[0],
                                  first_frame_ms=round((frame.captured - start) * 1000, 1))
            except RuntimeError as error:
                success = False
                result.update(status="FAIL", error=str(error))
            result["startup_errors"] = camera.startup_errors
            print(json.dumps(result), flush=True)
            if camera.worker.is_alive():
                return 1
            sleep(0.25)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
