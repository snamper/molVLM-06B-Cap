import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "18003"))

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    from app.server import app

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
