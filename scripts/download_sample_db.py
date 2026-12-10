"""Download the Chinook sample SQLite database into data/chinook.db."""

from pathlib import Path
import urllib.request

CHINOOK_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
)


def download_chinook(dest: Path | None = None) -> Path:
    """Download the Chinook SQLite database if it does not already exist."""
    project_root = Path(__file__).resolve().parent.parent
    target = dest or (project_root / "data" / "chinook.db")
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and target.stat().st_size > 0:
        print(f"Database already exists at {target}")
        return target

    print(f"Downloading Chinook database from {CHINOOK_URL}...")
    urllib.request.urlretrieve(CHINOOK_URL, target)
    print(f"Saved Chinook database to {target} ({target.stat().st_size:,} bytes)")
    return target


if __name__ == "__main__":
    download_chinook()
