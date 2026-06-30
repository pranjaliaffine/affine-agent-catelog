"""Object storage abstraction.

Agents depend on the ``BlobStorage`` Protocol. The Azure implementation
lazy-imports ``azure.storage.blob.aio``; ``InMemoryBlobStorage`` backs tests.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BlobStorage(Protocol):
    async def upload(
        self, key: str, data: bytes, *, container: str | None = None, overwrite: bool = True
    ) -> str: ...

    async def download(self, key: str, *, container: str | None = None) -> bytes: ...

    async def list(self, prefix: str = "", *, container: str | None = None) -> list[str]: ...

    async def delete(self, key: str, *, container: str | None = None) -> bool: ...


class AzureBlobStorage:
    """Async Azure Blob Storage client."""

    def __init__(
        self,
        *,
        connection_string: str | None = None,
        account_url: str | None = None,
        default_container: str = "agent-artifacts",
    ) -> None:
        if not (connection_string or account_url):
            raise ValueError("Azure Blob requires connection_string or account_url.")
        self._conn = connection_string
        self._account_url = account_url
        self._default_container = default_container
        self._service: Any | None = None

    def _service_client(self) -> Any:
        if self._service is None:
            from azure.storage.blob.aio import BlobServiceClient  # lazy

            if self._conn:
                self._service = BlobServiceClient.from_connection_string(self._conn)
            else:
                from azure.identity.aio import DefaultAzureCredential

                self._service = BlobServiceClient(
                    account_url=self._account_url, credential=DefaultAzureCredential()
                )
        return self._service

    def _container(self, container: str | None) -> str:
        return container or self._default_container

    async def upload(
        self, key: str, data: bytes, *, container: str | None = None, overwrite: bool = True
    ) -> str:
        client = self._service_client().get_blob_client(self._container(container), key)
        async with client:
            await client.upload_blob(data, overwrite=overwrite)
        return key

    async def download(self, key: str, *, container: str | None = None) -> bytes:
        client = self._service_client().get_blob_client(self._container(container), key)
        async with client:
            stream = await client.download_blob()
            return await stream.readall()

    async def list(self, prefix: str = "", *, container: str | None = None) -> list[str]:
        client = self._service_client().get_container_client(self._container(container))
        names: list[str] = []
        async with client:
            async for blob in client.list_blobs(name_starts_with=prefix):
                names.append(blob.name)
        return names

    async def delete(self, key: str, *, container: str | None = None) -> bool:
        client = self._service_client().get_blob_client(self._container(container), key)
        async with client:
            await client.delete_blob()
        return True

    async def aclose(self) -> None:
        if self._service is not None:
            await self._service.close()


class InMemoryBlobStorage:
    """Dict-backed storage for tests and local development."""

    def __init__(self, default_container: str = "agent-artifacts") -> None:
        self._default = default_container
        self._store: dict[str, dict[str, bytes]] = {}

    def _bucket(self, container: str | None) -> dict[str, bytes]:
        return self._store.setdefault(container or self._default, {})

    async def upload(
        self, key: str, data: bytes, *, container: str | None = None, overwrite: bool = True
    ) -> str:
        bucket = self._bucket(container)
        if key in bucket and not overwrite:
            raise FileExistsError(key)
        bucket[key] = data
        return key

    async def download(self, key: str, *, container: str | None = None) -> bytes:
        return self._bucket(container)[key]

    async def list(self, prefix: str = "", *, container: str | None = None) -> list[str]:
        return sorted(k for k in self._bucket(container) if k.startswith(prefix))

    async def delete(self, key: str, *, container: str | None = None) -> bool:
        return self._bucket(container).pop(key, None) is not None


__all__ = ["BlobStorage", "AzureBlobStorage", "InMemoryBlobStorage"]
