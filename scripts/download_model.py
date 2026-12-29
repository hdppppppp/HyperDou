"""Run only in CI/container builds. Pin and verify the published model bytes."""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

MODEL_REVISION = "df1e16ebd09de7054aa8a0fac233fa84932fc71f"
MODEL_FILENAME = "hyperdou_net_v1.0_bf16.pt"
MODEL_SHA256 = "1d83b2e712c660ac5bacb5602fb879327f90e38f343d007ed433382817e7a672"
MODEL_URL = f"https://huggingface.co/ysyms/HyperDou/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"


def main():
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / (MODEL_FILENAME + ".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=120) as response, temporary.open("wb") as output:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 64 * 1024 * 1024:
                        raise ValueError("checkpoint exceeds expected size budget")
                    output.write(chunk)
            with temporary.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != MODEL_SHA256:
                raise ValueError("downloaded checkpoint SHA-256 mismatch")
            temporary.replace(destination / MODEL_FILENAME)
            (destination / "model-manifest.json").write_text(json.dumps({
                "repository": "ysyms/HyperDou", "revision": MODEL_REVISION,
                "filename": MODEL_FILENAME, "sha256": MODEL_SHA256,
                "source": MODEL_URL, "license": "MIT",
            }, indent=2) + "\n", encoding="utf-8")
            return
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    main()
