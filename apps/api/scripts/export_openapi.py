"""Export the contract from the same application factory used in production."""

import argparse
import json
from pathlib import Path

from sada.main import app

CONTRACT = Path(__file__).resolve().parents[3] / "packages/contracts/openapi.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on contract drift")
    args = parser.parse_args()
    schema = json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if not CONTRACT.exists() or CONTRACT.read_text(encoding="utf-8") != schema:
            raise SystemExit("Contract drift. Run python -m scripts.export_openapi in apps/api.")
        print("OpenAPI contract matches FastAPI.")
        return
    CONTRACT.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT.write_text(schema, encoding="utf-8", newline="\n")
    print(f"Exported {CONTRACT.name}")


if __name__ == "__main__":
    main()
