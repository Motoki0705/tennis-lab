"""Provision and identify the PostgreSQL instance used by a match build."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OWNER_LABEL = "org.tennis-lab.tennis-web.owner"
INSTANCE_LABEL = "org.tennis-lab.tennis-web.instance"
DB_NAME = "tennis_web_dev"
DB_ROLE = "tennis_web_builder"
DATA_MOUNT = "/var/lib/postgresql/data"


def _docker(
    *args: str, input_text: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["docker", *args],
        input=input_text,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if check and result.returncode:
        raise ValueError(f"Docker {args[0]} failed: {result.stderr.strip()}")
    return result


def _inspect(kind: str, value: str) -> dict[str, Any] | None:
    result = _docker(kind, "inspect", value, check=False)
    if result.returncode:
        if re.search(
            r"\bno such (?:object|container|volume)(?:[:\s]|$)",
            result.stderr,
            re.IGNORECASE,
        ):
            return None
        raise ValueError(f"Docker {kind} inspect failed: {result.stderr.strip()}")
    [record] = json.loads(result.stdout)
    return dict(record)


@dataclass(frozen=True)
class DatabaseSpec:
    container: str
    volume: str
    owner: str
    instance: str | None = None

    def __post_init__(self) -> None:
        for name in (self.container, self.volume):
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
                raise ValueError(
                    "Use a valid dedicated Docker container and volume name"
                )
            if re.match(
                r"(?:tennis-web-dev|tennis-lab-3523-pg)(?:$|-)|tennis-lab-3714", name
            ):
                raise ValueError(
                    "The match build requires a dedicated database. Shared databases are refused."
                )
        if not self.owner or (
            self.instance is not None
            and not re.fullmatch(r"[0-9a-f]{32}", self.instance)
        ):
            raise ValueError("Invalid dedicated PostgreSQL ownership")

    @property
    def labels(self) -> dict[str, str]:
        labels = {OWNER_LABEL: self.owner}
        if self.instance is not None:
            labels[INSTANCE_LABEL] = self.instance
        return labels

    def owns(self, labels: dict[str, str] | None) -> bool:
        return all(
            (labels or {}).get(key) == value for key, value in self.labels.items()
        )


@dataclass(frozen=True)
class Database:
    spec: DatabaseSpec
    container_id: str
    port: int

    def psql(self, *args: str, input_text: str | None = None) -> str:
        return _docker(
            "exec",
            "-i",
            self.container_id,
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            DB_ROLE,
            "-d",
            DB_NAME,
            *args,
            input_text=input_text,
        ).stdout.strip()

    def environment(self) -> dict[str, str]:
        import psycopg

        system = self.psql("-Atqc", "SELECT system_identifier FROM pg_control_system()")
        with psycopg.connect(
            host="127.0.0.1",
            port=self.port,
            dbname=DB_NAME,
            user=DB_ROLE,
            password=DB_ROLE,
            connect_timeout=10,
        ) as connection:
            row = connection.execute(
                "SELECT system_identifier::text, current_setting('cluster_name') FROM pg_control_system()"
            ).fetchone()
        instance = self.spec.instance or os.environ.get(
            "TENNIS_ANALYTICS_EXPECTED_CLUSTER"
        )
        if (
            not system
            or row is None
            or row[0] != system
            or (instance is not None and row[1] != instance)
        ):
            raise ValueError(
                "The loopback PostgreSQL connection differs from the dedicated container"
            )
        environment = {
            **os.environ,
            "PYTHONHASHSEED": "0",
            "CUDA_VISIBLE_DEVICES": "",
            **dict.fromkeys(
                (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                ),
                "1",
            ),
            "DATABASE_URL": f"postgresql+psycopg://{DB_ROLE}:{DB_ROLE}@127.0.0.1:{self.port}/{DB_NAME}",
            "TENNIS_ANALYTICS_EXPECTED_SYSTEM_IDENTIFIER": system,
        }
        environment.pop("FACTS_REFERENCE_DATABASE_URL", None)
        if instance is not None:
            environment["TENNIS_ANALYTICS_EXPECTED_CLUSTER"] = instance
        return environment

    def receipt(self) -> dict[str, Any]:
        return {
            "container": self.spec.container,
            "volume": self.spec.volume,
            "owner": self.spec.owner,
            "instance": self.spec.instance,
            "container_id": self.container_id,
            "port": self.port,
            "reviewed_database": DB_NAME,
            "auto_database": "tennis_analytics",
        }


def _owned_volume(spec: DatabaseSpec) -> bool:
    volume = _inspect("volume", spec.volume)
    return volume is not None and spec.owns(volume.get("Labels"))


def connect_database(
    spec: DatabaseSpec, *, port: int, target: str | None = None
) -> Database:
    if target is not None and not re.fullmatch(r"[0-9a-f]{64}", target):
        raise ValueError("Expected a full Docker container ID")
    record = _inspect("container", target or spec.container)
    if (
        not 1 <= port <= 65535
        or record is None
        or record["Name"] != f"/{spec.container}"
        or not record["State"]["Running"]
        or not spec.owns(record["Config"].get("Labels"))
        or (record["Config"].get("Labels") or {}).get("com.docker.compose.project")
        == "tennis-web-dev"
        or record["NetworkSettings"]["Ports"].get("5432/tcp")
        != [{"HostIp": "127.0.0.1", "HostPort": str(port)}]
        or [
            (m["Type"], m.get("Name"), m["RW"])
            for m in record["Mounts"]
            if m["Destination"] == DATA_MOUNT
        ]
        != [("volume", spec.volume, True)]
    ):
        raise ValueError(
            "The PostgreSQL container, owner label, data volume or loopback port does not match"
        )
    if not _owned_volume(spec):
        raise ValueError(
            "The PostgreSQL data volume must have the same dedicated owner label"
        )
    container_id = str(record["Id"])
    if not re.fullmatch(r"[0-9a-f]{64}", container_id) or (
        target is not None and target != container_id
    ):
        raise ValueError("Docker returned a different PostgreSQL container ID")
    return Database(spec, container_id, port)


def remove_database(spec: DatabaseSpec) -> None:
    """Remove only resources carrying the instance token written before creation."""
    if spec.instance is None:
        raise ValueError("Removing a PostgreSQL instance requires its ownership token")
    container = _inspect("container", spec.container)
    if container is not None and spec.owns(container["Config"].get("Labels")):
        _docker("rm", "-f", str(container["Id"]))
    volume = _inspect("volume", spec.volume)
    if volume is not None:
        if not spec.owns(volume.get("Labels")):
            raise ValueError(
                "Refusing to remove a PostgreSQL volume with different ownership"
            )
        _docker("volume", "rm", spec.volume)


def start_database(spec: DatabaseSpec, *, data: Path | None = None) -> Database:
    if spec.instance is None:
        raise ValueError(
            "Provisioning a PostgreSQL instance requires an ownership token"
        )
    if _inspect("container", spec.container) or _inspect("volume", spec.volume):
        raise ValueError("Provide a new container and volume name")
    labels = [
        item
        for key, value in spec.labels.items()
        for item in ("--label", f"{key}={value}")
    ]
    options, user = [], []
    if data is not None:
        data.mkdir(mode=0o700)
        options = ["--opt", "type=none", "--opt", "o=bind", "--opt", f"device={data}"]
        user = ["--user", f"{os.getuid()}:{os.getgid()}"]
    try:
        _docker("volume", "create", *labels, *options, spec.volume)
        if not _owned_volume(spec):
            raise ValueError("The volume was not created by this preparation")
        container_id = _docker(
            "create",
            "--name",
            spec.container,
            *labels,
            *user,
            "--network",
            "bridge",
            "--log-driver",
            "local",
            "--log-opt",
            "max-size=5m",
            "--publish",
            "127.0.0.1::5432",
            "--mount",
            f"type=volume,source={spec.volume},target={DATA_MOUNT},volume-nocopy",
            "--env",
            f"POSTGRES_USER={DB_ROLE}",
            "--env",
            f"POSTGRES_PASSWORD={DB_ROLE}",
            "--env",
            f"POSTGRES_DB={DB_NAME}",
            "postgres:17",
            "-c",
            f"cluster_name={spec.instance}",
        ).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError("Docker did not return a full PostgreSQL container ID")
        # Check again while the stopped container holds the mount.
        if not _owned_volume(spec):
            raise ValueError("The mounted volume was not created by this preparation")
        _docker("start", container_id)
        address = _docker("port", container_id, "5432/tcp").stdout.strip()
        match = re.fullmatch(r"127\.0\.0\.1:([0-9]+)", address)
        if match is None:
            raise ValueError("PostgreSQL must publish one IPv4 loopback port")
        deadline = time.monotonic() + 120
        while _docker(
            "exec",
            container_id,
            "pg_isready",
            "-q",
            "-h",
            "127.0.0.1",
            "-U",
            DB_ROLE,
            "-d",
            DB_NAME,
            check=False,
        ).returncode:
            if time.monotonic() >= deadline:
                raise ValueError("Dedicated PostgreSQL did not become ready")
            time.sleep(0.5)
        return connect_database(spec, port=int(match[1]), target=container_id)
    except BaseException as error:
        try:
            remove_database(spec)
        except Exception as cleanup_error:
            error.add_note(str(cleanup_error))
        raise
