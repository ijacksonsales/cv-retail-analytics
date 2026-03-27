from fastapi import FastAPI
from sqlalchemy.orm import sessionmaker

from app.api.routes import router, _get_session


def create_app(session_factory: sessionmaker, orchestrator=None) -> FastAPI:
    """FastAPI application factory."""
    app = FastAPI(title="CV Retail Analytics", version="1.0.0")

    def get_session():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[_get_session] = get_session
    app.include_router(router)

    if orchestrator is not None:
        app.state.orchestrator = orchestrator

    return app
