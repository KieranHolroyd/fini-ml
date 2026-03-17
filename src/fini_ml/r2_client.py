from __future__ import annotations

from typing import Iterator

import boto3
from botocore.config import Config

from .config import ExportConfig
from .models import ObjectInfo


class R2Client:
    def __init__(self, config: ExportConfig) -> None:
        self._bucket = config.bucket
        client_config = Config(
            retries={"max_attempts": config.retry_attempts, "mode": "standard"},
            max_pool_connections=max(config.max_workers * 2, 16),
            connect_timeout=config.connect_timeout_seconds,
            read_timeout=config.read_timeout_seconds,
        )
        self._client = boto3.client(
            "s3",
            endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region_name,
            config=client_config,
        )

    def iter_objects(self, prefix: str = "", start_after: str | None = None) -> Iterator[ObjectInfo]:
        paginator = self._client.get_paginator("list_objects_v2")
        pagination_args = {"Bucket": self._bucket, "Prefix": prefix}
        if start_after:
            pagination_args["StartAfter"] = start_after

        for page in paginator.paginate(**pagination_args):
            contents = page.get("Contents", [])
            for entry in contents:
                yield ObjectInfo(key=entry["Key"], size=int(entry.get("Size", 0)))

    def download_text(self, key: str) -> str:
        response = self._client.get_object(Bucket=self._bucket, Key=key)
        body = response["Body"]
        try:
            return body.read().decode("utf-8")
        finally:
            body.close()
