from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from studypilot.config import Settings


def create_db_engine(settings: Settings) -> Engine:
    """Create the application engine without logging its credential-bearing URL."""

    return create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a transaction-oriented synchronous session factory."""

    return sessionmaker(bind=engine, expire_on_commit=False)
