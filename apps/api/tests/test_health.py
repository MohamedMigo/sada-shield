import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sada.config import API_ROOT, database_path
from sada.main import create_app
from sada.schemas import Degraded, Healthy


class HealthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "nested" / "sada.sqlite3"
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(self.db)), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_health_opens_configured_database(self) -> None:
        for _ in range(2):
            response = await self.client.get("/api/v1/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(Healthy.model_validate(response.json()).database, "reachable")
        self.assertTrue(self.db.is_file())

    async def test_unreadable_database_returns_typed_503(self) -> None:
        self.db.parent.mkdir()
        self.db.write_bytes(b"invalid sqlite database" * 100)
        response = await self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(Degraded.model_validate(response.json()).database, "unavailable")
        self.assertNotIn(str(self.db), response.text)

    async def test_openapi_only_exposes_phase_zero_operation(self) -> None:
        paths = (await self.client.get("/openapi.json")).json()["paths"]
        self.assertEqual(set(paths), {"/api/v1/health"})
        self.assertEqual(set(paths["/api/v1/health"]["get"]["responses"]), {"200", "503"})

    def test_relative_env_path_is_anchored_to_api_project(self) -> None:
        with patch.dict(os.environ, {"SADA_DATABASE_PATH": "custom/db.sqlite3"}):
            self.assertEqual(database_path(), API_ROOT / "custom/db.sqlite3")
