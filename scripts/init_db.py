"""Initialize SentinelPay database tables from SQLAlchemy metadata."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.session import init_db
from sentinelpay_core.config import get_settings


def main() -> None:
    settings = get_settings()
    init_db(settings.database_url)
    print(f"Database initialized: {settings.database_url}")


if __name__ == "__main__":
    main()
