from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from studypilot.config import Settings


def create_db_engine(settings: Settings) -> Engine:
    """Create the application engine without logging its credential-bearing URL."""

    return create_engine(
        settings.database_url.get_secret_value(),
        pool_pre_ping=True,
    )


@contextmanager
def managed_db_engine(settings: Settings) -> Iterator[Engine]:
    """Create and reliably dispose one short-lived command engine."""

    engine = create_db_engine(settings)
    try:
        yield engine
    finally:
        engine.dispose()


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a transaction-oriented synchronous session factory."""

    return sessionmaker(bind=engine, expire_on_commit=False)
