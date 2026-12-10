"""
SQLiteStorage: round trip through the engine, persistence across
reconnects, scope handling, key rotation, and the audit log.
"""

import sqlite3

import pytest

from pii_protect import PIIMaskingEngine
from pii_protect.crypto import AESGCMCipher
from pii_protect.storage import SQLiteStorage
from pii_protect.tokens import DeterministicTokenGenerator
from pii_protect.types import TokenRecord

TEXT = "Contact priya@example.com about PAN ABCDE1234F."
TOKENS = DeterministicTokenGenerator(salt=DeterministicTokenGenerator.generate_salt())


def _engine(path, key) -> PIIMaskingEngine:
    return PIIMaskingEngine(
        storage=SQLiteStorage(path), encryption_key=key, token_generator=TOKENS
    )


def _record(token: str, scope=None) -> TokenRecord:
    return TokenRecord(
        token_value=token,
        entity_type="EMAIL",
        ciphertext=b"cipher",
        iv=b"iv",
        tag=b"tag",
        original_length=6,
        value_hash=f"hash-{token}",
        scope=scope,
    )


@pytest.fixture
async def storage(tmp_path):
    async with SQLiteStorage(tmp_path / "nested" / "vault.db") as backend:
        yield backend


async def test_round_trip_survives_reconnect(tmp_path):
    path = tmp_path / "vault.db"
    key = AESGCMCipher.generate_key()

    async with _engine(path, key) as engine:
        masked = await engine.mask(TEXT, scope="doc-1")
    assert "priya@example.com" not in masked.masked_text

    async with _engine(path, key) as engine:
        assert await engine.unmask(masked.masked_text, scope="doc-1") == TEXT


async def test_key_rotation(tmp_path):
    old_key, new_key = AESGCMCipher.generate_key(), AESGCMCipher.generate_key()
    path = tmp_path / "vault.db"

    async with _engine(path, old_key) as engine:
        masked = await engine.mask(TEXT)
        await engine.rotate_encryption_key(new_key)

    async with _engine(path, new_key) as engine:
        assert await engine.unmask(masked.masked_text) == TEXT


async def test_put_is_idempotent_and_lookups_respect_scope(storage):
    await storage.put(_record("a"))
    await storage.put(_record("a"))
    await storage.put(_record("b", scope="doc-1"))

    assert await storage.find_by_value_hash("hash-a", None) == "a"
    assert await storage.find_by_value_hash("hash-a", "doc-1") is None
    assert await storage.find_by_value_hash("hash-b", "doc-1") == "b"
    assert set(await storage.get_many(["a", "b", "missing"])) == {"a", "b"}
    assert [r.token_value async for r in storage.all_records()] == ["a", "b"]


async def test_large_batches_are_chunked(storage):
    tokens = [f"t{i:05d}" for i in range(2000)]
    for token in tokens:
        await storage.put(_record(token))

    assert len(await storage.get_many(tokens)) == len(tokens)
    assert [r.token_value async for r in storage.all_records()] == tokens


async def test_delete_by_scope_cascades_to_access_log(tmp_path):
    path = tmp_path / "vault.db"
    async with SQLiteStorage(path) as storage:
        await storage.put(_record("a"))
        await storage.put(_record("b", scope="doc-1"))
        await storage.log_access("a", "MASK", "tester")
        await storage.log_access("b", "MASK", "tester", "doc-1")

        assert await storage.delete_by_scope("doc-1") == 1
        assert await storage.get("b") is None
        assert await storage.delete_by_scope(None) == 1

    conn = sqlite3.connect(path)
    assert conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0] == 0
    conn.close()


async def test_use_before_connect_raises(tmp_path):
    with pytest.raises(RuntimeError):
        await SQLiteStorage(tmp_path / "vault.db").get("a")
