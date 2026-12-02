"""Record schemas for the tennis domain corpus."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Language = Literal["ja", "en"]
Sport = Literal["tennis", "soft_tennis"]
Split = Literal["train", "dev", "test"]
MediaType = Literal["text/html", "application/pdf", "application/xml"]
BlockedStatus = Literal["held", "excluded"]
AdmissionLayer = Literal["verified_knowledge", "wide_text", "synthetic"]
AuditLevel = Literal["full_gate", "group_sampled"]


def public_url(value: str) -> str:
    """Normalize an anonymous HTTP(S) URL before policy matching and requesting."""
    if re.search(r"[\x00-\x20\x7f\\#]|%(?![0-9a-fA-F]{2})", value):
        raise ValueError("use an HTTP(S) URL without whitespace, fragment or escapes")
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("HTTP(S) URL with no credentials required")
    host = parts.hostname.encode("idna").decode("ascii")
    if ":" in host:
        host = f"[{host}]"
    if parts.port and parts.port != {"http": 80, "https": 443}[parts.scheme]:
        host = f"{host}:{parts.port}"
    path = quote(parts.path or "/", safe="/%:!$&'()*+,;=@[]")
    query = quote(parts.query, safe="/?%:!$&'()*+,;=@[]")
    return urlunsplit((parts.scheme, host, path, query, ""))


PublicURL = Annotated[str, AfterValidator(public_url)]


class CorpusRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class DatasetOrigin(CorpusRecord):
    dataset: NonEmpty
    split: Literal["train", "val", "dev", "test"]
    locator: NonEmpty

    @property
    def is_meiji_evaluation(self) -> bool:
        return (
            self.dataset.lower().replace("_", "-") == "meiji-4cam"
            and self.split != "train"
        )


class SourceCandidate(CorpusRecord):
    id: Identifier
    url: PublicURL | None = None
    title: NonEmpty
    authors: tuple[NonEmpty, ...] = ()
    publisher: NonEmpty | None = None
    edition: NonEmpty | None = None
    effective_year: Annotated[int, Field(ge=1800, le=9999)] | None = None
    language: Language
    sport: Sport
    origin: Literal["original", "synthetic"] = "original"
    parent_source_ids: tuple[Identifier, ...] = ()
    dataset_origin: DatasetOrigin | None = None
    license: NonEmpty | None = None
    access: Literal["public", "restricted", "unknown"] = "unknown"
    terms_status: Literal[
        "permits", "no_prohibition", "prohibits", "personal_use_only", "unknown"
    ] = "unknown"
    terms_url: PublicURL | None = None
    terms_evidence: NonEmpty | None = None
    terms_checked_at: AwareDatetime | None = None
    permission_basis: Literal["explicit_license", "article_30_4"] | None = None
    permission_evidence: NonEmpty | None = None
    exclusion_reason: NonEmpty | None = None

    def model_post_init(self, context: Any) -> None:
        if self.origin == "synthetic" and (self.url or not self.parent_source_ids):
            raise ValueError("synthetic sources require parent IDs and have no URL")
        if self.origin == "original" and self.url is None:
            raise ValueError("original sources require a URL")
        if self.id in self.parent_source_ids:
            raise ValueError("a source cannot be its own parent")

    def collection_block(self) -> tuple[BlockedStatus, str] | None:
        if self.exclusion_reason:
            return "excluded", self.exclusion_reason
        if self.dataset_origin and self.dataset_origin.is_meiji_evaluation:
            return "excluded", "meiji-4cam evaluation provenance"
        if self.terms_status == "personal_use_only":
            return (
                "excluded",
                "terms restrict use to personal, private, non-commercial use",
            )
        if self.access == "restricted" or self.terms_status == "prohibits":
            return "excluded", "access or terms prohibit collection"
        if (
            self.access != "public"
            or self.terms_status == "unknown"
            or not (self.terms_url and self.terms_evidence and self.terms_checked_at)
            or not (self.permission_basis and self.permission_evidence)
            or (self.permission_basis == "explicit_license" and not self.license)
        ):
            return "held", "anonymous access or terms/permission evidence is incomplete"
        return None


class RobotsCheck(CorpusRecord):
    target_url: PublicURL
    url: PublicURL
    checked_at: AwareDatetime
    user_agent: NonEmpty
    status_code: Annotated[int, Field(ge=100, le=599)] | None = None
    content_hash: Digest | None = None
    verdict: Literal["allow", "deny", "unknown"]
    reason: NonEmpty
    min_interval_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]

    def model_post_init(self, context: Any) -> None:
        target = urlsplit(self.target_url)
        if self.url != f"{target.scheme}://{target.netloc}/robots.txt":
            raise ValueError(
                "robots evidence must refer to the target origin's robots.txt"
            )
        if self.verdict == "allow" and (
            self.status_code not in {200, 404, 410} or self.content_hash is None
        ):
            raise ValueError(
                "allowing collection requires a recognized robots response"
            )


class RawArtifact(CorpusRecord):
    content_hash: Digest
    size_bytes: Annotated[int, Field(gt=0)]
    media_type: MediaType
    charset: NonEmpty | None = None
    acquired_at: AwareDatetime


class SourceRecord(SourceCandidate):
    status: Literal["candidate", "acquired", "derived", "held", "excluded"]
    reason: NonEmpty | None = None
    robots: RobotsCheck | None = None
    raw: RawArtifact | None = None

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.status in {"held", "excluded"} and not self.reason:
            raise ValueError("blocked sources require a reason")
        if self.robots and self.robots.target_url != self.url:
            raise ValueError("robots evidence must match the source URL")
        if self.status == "acquired":
            if (
                self.origin != "original"
                or self.collection_block()
                or self.raw is None
                or self.robots is None
                or self.robots.verdict != "allow"
                or self.robots.content_hash is None
                or self.raw.acquired_at < self.robots.checked_at
            ):
                raise ValueError(
                    "acquired sources require permission, robots and raw evidence"
                )
        elif self.raw is not None:
            raise ValueError("raw evidence requires an acquired source")
        if self.status == "derived" and (self.origin != "synthetic" or self.robots):
            raise ValueError("derived sources require synthetic provenance")


class CleanSection(CorpusRecord):
    locator: NonEmpty
    text: NonEmpty


class CleanDocument(CorpusRecord):
    source_id: Identifier
    raw_hash: Digest
    content_hash: Digest
    language: Language
    sport: Sport
    edition: NonEmpty | None
    effective_year: int | None
    extractor: NonEmpty
    sections: Annotated[tuple[CleanSection, ...], Field(min_length=1)]
    empty_pages: tuple[Annotated[int, Field(gt=0)], ...] = ()

    @property
    def text(self) -> str:
        return "\n\n".join(section.text for section in self.sections)

    def model_post_init(self, context: Any) -> None:
        if self.content_hash != sha256(self.text.encode()).hexdigest():
            raise ValueError("clean content_hash does not match the section text")
        if len({section.locator for section in self.sections}) != len(self.sections):
            raise ValueError("clean section locators must be unique")


class Citation(CorpusRecord):
    source_id: Identifier
    locator: NonEmpty


class RuleVersion(CorpusRecord):
    organization: NonEmpty
    edition: NonEmpty


class KnowledgeItem(CorpusRecord):
    id: Identifier
    sport: Sport
    language: Language
    rule_version: RuleVersion | None
    topic_path: tuple[NonEmpty, NonEmpty, NonEmpty]
    label_links: tuple[NonEmpty, ...] = ()
    definition: NonEmpty
    scope: NonEmpty | None = None
    conditions: tuple[NonEmpty, ...] = ()
    camera_evidence: tuple[NonEmpty, ...] = ()
    auxiliary_evidence: tuple[NonEmpty, ...] = ()
    sequence: tuple[NonEmpty, ...] = ()
    contrasts: tuple[NonEmpty, ...] = ()
    positive_examples: tuple[NonEmpty, ...] = ()
    negative_examples: tuple[NonEmpty, ...] = ()
    exceptions: tuple[NonEmpty, ...] = ()
    indeterminate_when: tuple[NonEmpty, ...] = ()
    sport_differences: tuple[NonEmpty, ...] = ()
    citations: Annotated[tuple[Citation, ...], Field(min_length=1)]

    def model_post_init(self, context: Any) -> None:
        if set(self.label_links).difference(EVENT_SUBTYPES_V4):
            raise ValueError("label_links must use V4 subtype names")


class SourceAssignment(CorpusRecord):
    group_id: Identifier
    split: Split


class TrainingRowV1(CorpusRecord):
    """Historical curation row, with its original approval meaning."""

    id: Identifier
    text: Annotated[str, Field(min_length=1)]
    source_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    sport: Sport
    language: Language
    topic_path: tuple[NonEmpty, NonEmpty, NonEmpty]
    label_links: tuple[NonEmpty, ...] = ()
    data_type: Literal["natural", "synthetic"]
    license: NonEmpty
    quality_status: Literal["pending", "approved", "rejected"]
    content_hash: Digest
    split: Split

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if (
            not self.text.strip()
            or self.content_hash != sha256(self.text.encode()).hexdigest()
        ):
            raise ValueError("text must be nonblank and match content_hash")
        if set(self.label_links).difference(EVENT_SUBTYPES_V4):
            raise ValueError("label_links must use V4 subtype names")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("duplicate source_ids")


class TrainingAdmission(CorpusRecord):
    admission_layer: AdmissionLayer
    audit_level: AuditLevel

    def model_post_init(self, context: Any) -> None:
        if (
            self.admission_layer == "verified_knowledge"
            and self.audit_level != "full_gate"
        ):
            raise ValueError("verified_knowledge requires full_gate")
        if self.admission_layer == "wide_text" and self.audit_level != "group_sampled":
            raise ValueError("wide_text requires group_sampled")


class TrainingRow(TrainingRowV1, TrainingAdmission):
    """A training row with an explicit layer and release audit policy."""

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if (self.admission_layer == "synthetic") != (self.data_type == "synthetic"):
            raise ValueError(
                "admission_layer and data_type must agree on synthetic text"
            )


class TrainingShardManifest(CorpusRecord):
    split: Split
    sha256: Digest
    row_admissions: Annotated[dict[Identifier, TrainingAdmission], Field(min_length=1)]


class TrainingManifest(CorpusRecord):
    """Metadata-only manifest for shards using TrainingRow."""

    schema_version: Literal["domain_corpus.training.v2"]
    version: Identifier
    shards: Annotated[dict[Identifier, TrainingShardManifest], Field(min_length=1)]
    audit_artifacts_sha256: Annotated[dict[Identifier, Digest], Field(min_length=1)]
