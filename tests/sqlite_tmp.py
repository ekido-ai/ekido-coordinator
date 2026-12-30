"""Temporary SQLite database file for tests that use more than one thread."""

import tempfile
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine


def temp_sqlite_engine(test_case, *, timeout: float = 30) -> Engine:
    """Open a SQLite file in a temp folder with a normal pool and busy timeout.

    Disposes the engine before removing the folder so Windows can delete the file.
    """
    folder = tempfile.TemporaryDirectory()
    path = Path(folder.name) / "test.db"
    engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"timeout": timeout})

    @event.listens_for(engine, "connect")
    def _configure(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    with engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA journal_mode=WAL")

    def cleanup() -> None:
        engine.dispose()
        folder.cleanup()

    test_case.addCleanup(cleanup)
    return engine
