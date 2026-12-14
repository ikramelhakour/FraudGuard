"""Create separate local credentials once. Never overwrite an existing secret."""
from pathlib import Path
import secrets

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    admin = root / ".env.admin"
    app = root / ".env"
    if admin.exists() or app.exists():
        raise SystemExit("Existing configuration found. Refusing to overwrite.")
    template = (root / ".env.example").read_text(encoding="utf8")
    with admin.open("x", encoding="ascii", newline="") as f:
        f.write(secrets.token_hex(32))
    with app.open("x", encoding="utf8") as f:
        f.write(template.replace("FG_DB_PASSWORD=", "FG_DB_PASSWORD=" + secrets.token_hex(32)))
