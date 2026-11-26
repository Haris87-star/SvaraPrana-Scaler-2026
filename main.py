"""
SvaraPrana (स्वरप्राण) - Unified ASGI Entrypoint
Scaler × Wispr Flow Hackathon 2026
Re-exports the unified FastAPI application from server.py so both `uvicorn server:app`
and `uvicorn main:app` launch the full persistent application.
"""

from server import app

__all__ = ["app"]

if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
