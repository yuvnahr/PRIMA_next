"""Reuse branch imports across trials while opening a fresh runtime per family."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from runtime_worker import execute_family


def main():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    for line in sys.stdin:
        request = json.loads(line)
        directory = Path(request.pop("directory"))
        try:
            directory.mkdir(parents=True, exist_ok=False)
            with redirect_stdout(sys.stderr):
                result = asyncio.run(execute_family(directory=directory, **request))
            if result["initial_memory"]:
                raise RuntimeError("A fresh family began with nonempty memory")
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result, ensure_ascii=True, default=str), flush=True)


if __name__ == "__main__":
    main()
