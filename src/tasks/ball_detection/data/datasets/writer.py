"""Stage complete datasets and publish them without replacing an existing root."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    SPLITS,
    TRACKNET_COLUMNS,
    ClipMetadata,
    DatasetName,
    FrameRecord,
    Split,
    TrackNetClip,
    validate_clip_paths,
)
from src.tasks.ball_detection.data.datasets.integrity import (
    MANIFEST,
    FileEntry,
    HashManifest,
    file_hash,
)
from src.tasks.ball_detection.data.datasets.reader import (
    CLIPS_FILE,
    JPEG_INDEX_DTYPE,
    SPLITS_FILE,
    BallDataset,
    check_image_index,
)
from src.tasks.ball_detection.data.datasets.rows import check_frames
from src.tasks.base.annotation.contracts import (
    Document,
    canonical_bytes,
    content_digest,
    relative_path,
)
from src.utils.atomic_rename import RENAME_NOREPLACE, renameat2


class DatasetWriter:
    def __init__(self, stage: Path, destination: Path, dataset: DatasetName) -> None:
        self.stage = stage
        self.destination = destination
        self.dataset = dataset
        self._files: dict[str, FileEntry] = {}
        self._written_clips: dict[str, ClipMetadata] = {}

    def _path(self, name: str) -> Path:
        relative: str = relative_path(name)
        path = self.stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _write(self, name: str, parts: Iterable[bytes]) -> None:
        digest = hashlib.sha256()
        size = 0
        with self._path(name).open("xb") as handle:
            for data in parts:
                handle.write(data)
                digest.update(data)
                size += len(data)
        self._files[name] = (name, size, digest.hexdigest())

    def sidecar(self, name: str, document: Document) -> None:
        self._write(
            name,
            [
                canonical_bytes(document.model_dump(mode="json", exclude_unset=True))
                + b"\n"
            ],
        )

    def _annotations(self, clip: ClipMetadata, rows: tuple[FrameRecord, ...]) -> None:
        check_frames(clip, rows)
        if isinstance(clip, TrackNetClip):
            text = io.StringIO(newline="")
            writer = csv.DictWriter(
                text, fieldnames=TRACKNET_COLUMNS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(row.model_dump() for row in rows)
            self._write(clip.annotation, [text.getvalue().encode("utf-8")])
        else:
            self._write(
                clip.annotation,
                (row.model_dump_json().encode("utf-8") + b"\n" for row in rows),
            )

    def _index(
        self, clip: ClipMetadata, offsets: NDArray[np.int64], lengths: NDArray[np.int64]
    ) -> None:
        check_image_index(
            offsets, lengths, clip.frame_count, self._files[clip.shard][1]
        )
        index = io.BytesIO()
        np.savez(index, offset=offsets, length=lengths)
        self._write(clip.image_index, [index.getvalue()])

    def link_clip(
        self,
        clip: ClipMetadata,
        rows: tuple[FrameRecord, ...],
        shard: Path,
        offsets: NDArray[np.int64],
        lengths: NDArray[np.int64],
    ) -> str:
        """Reuse JPEG storage on the same filesystem and record its content SHA-256."""
        validate_clip_paths(clip)
        self._annotations(clip, rows)
        status = shard.lstat()
        if not stat.S_ISREG(status.st_mode):
            raise ValueError(f"{shard}: expected a regular source shard")
        destination = self._path(clip.shard)
        os.link(shard, destination, follow_symlinks=False)
        if not os.path.samestat(status, destination.stat()):
            raise ValueError(f"{shard}: source shard identity changed before linking")
        check_image_index(offsets, lengths, clip.frame_count, status.st_size)
        _, size, digest = file_hash(destination, jpeg_lengths=map(int, lengths))
        shard_digest: str = digest
        self._files[clip.shard] = (clip.shard, size, digest)
        self._index(clip, offsets, lengths)
        self._written_clips[clip.clip_id] = clip
        return shard_digest

    def encode_clip(
        self,
        clip: ClipMetadata,
        frames: Iterable[tuple[FrameRecord, NDArray[np.uint8]]],
    ) -> None:
        """Encode BGR images as Q90 JPEG, updating the digest as bytes are written."""
        validate_clip_paths(clip)
        rows: list[FrameRecord] = []
        offsets: list[int] = []
        lengths: list[int] = []
        shape = (clip.image_size[1], clip.image_size[0], 3)

        def jpeg_parts() -> Iterator[bytes]:
            offset = 0
            for row, image in frames:
                if image.shape != shape or image.dtype != np.uint8:
                    raise ValueError(
                        f"{clip.clip_id} frame {row.frame_index}: expected BGR uint8 {shape}"
                    )
                success, jpeg = cv2.imencode(
                    ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90]
                )
                if not success:
                    raise ValueError(
                        f"{clip.clip_id} frame {row.frame_index}: JPEG encode failed"
                    )
                payload = jpeg.tobytes()
                offsets.append(offset)
                lengths.append(len(payload))
                rows.append(row)
                yield payload
                offset += len(payload)

        self._write(clip.shard, jpeg_parts())
        self._annotations(clip, tuple(rows))
        self._index(
            clip,
            np.asarray(offsets, dtype=JPEG_INDEX_DTYPE),
            np.asarray(lengths, dtype=JPEG_INDEX_DTYPE),
        )
        self._written_clips[clip.clip_id] = clip

    def publish(self, records: Iterable[tuple[ClipMetadata, Split]]) -> str:
        """Commit the completed camera-clips in caller-supplied presentation order."""
        records = tuple(records)
        by_id = {clip.clip_id: clip for clip, _ in records}
        if len(by_id) != len(records) or by_id != self._written_clips:
            raise ValueError("Published records differ from written clip metadata")
        self._write(
            CLIPS_FILE,
            (clip.model_dump_json().encode("utf-8") + b"\n" for clip, _ in records),
        )
        splits: dict[Split, list[str]] = {name: [] for name in SPLITS}
        for clip, split in records:
            splits[split].append(clip.clip_id)
        self._write(SPLITS_FILE, [canonical_bytes(splits) + b"\n"])
        files = tuple(entry for _, entry in sorted(self._files.items()))
        manifest = HashManifest(files=files, digest=content_digest(files))
        self.sidecar(MANIFEST, manifest)
        BallDataset(self.stage, self.dataset, expected_digest=manifest.digest)
        renameat2(self.stage, self.destination, flags=RENAME_NOREPLACE)
        digest: str = manifest.digest
        return digest


@contextmanager
def dataset_writer(destination: Path, dataset: DatasetName) -> Iterator[DatasetWriter]:
    destination = destination.absolute()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=f".{dataset}-", dir=destination.parent) as stage:
        yield DatasetWriter(Path(stage), destination, dataset)
