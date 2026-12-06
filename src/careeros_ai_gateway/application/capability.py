"""Provider-neutral capability contract, port and invocation use case."""

import re
import unicodedata
from collections.abc import Mapping
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue


def _camel(value: str) -> str:
    first, *rest = value.split("_")
    return first + "".join(part.title() for part in rest)


class ContractModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=_camel,
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


class AccountContext(ContractModel):
    account_id: UUID
    tenant_id: UUID
    scopes: tuple[str, ...] = ()


class CapabilityInvocation(ContractModel):
    capability_version: str = Field(pattern=r"^\d+\.\d+$")
    input_schema_version: str = Field(pattern=r"^\d+\.\d+$")
    input: dict[str, JsonValue] = Field(min_length=1)


class ExtractJobRequirementsInput(ContractModel):
    job_text: str = Field(min_length=1, max_length=30_000)
    source_language: str = Field(pattern=r"^[a-z]{2}(?:-[A-Z]{2})?$")


class ExtractedRequirement(ContractModel):
    category: str = Field(min_length=1, max_length=50)
    description: str = Field(min_length=1, max_length=500)
    required: bool
    evidence: tuple[str, ...] = Field(max_length=5)


class ExtractJobRequirementsOutput(ContractModel):
    requirements: tuple[ExtractedRequirement, ...] = Field(max_length=100)


CAREER_DIRECTION = "interpret-career-direction"
DISCOVERY_ROLES = "suggest-discovery-roles"


class CareerDirectionInput(ContractModel):
    text: str = Field(min_length=1, max_length=4_000, pattern=r"\S")


class CareerDirectionSuggestion(ContractModel):
    kind: Literal[
        "target_role",
        "target_sector",
        "objective",
        "work_preference",
        "achievement",
        "responsibility",
        "domain_knowledge",
        "constraint",
    ]
    excerpt: str = Field(min_length=1, max_length=400)


class CareerDirectionOutput(ContractModel):
    suggestions: tuple[CareerDirectionSuggestion, ...] = Field(max_length=20)

    def grounded_in(self, text: str) -> CareerDirectionOutput:
        retained = tuple(
            dict.fromkeys(
                item
                for item in self.suggestions
                if item.excerpt.strip()
                and item.excerpt in text
                and not any(marker in item.excerpt for marker in ("[EMAIL]", "[URL]", "[PHONE]"))
            )
        )
        return CareerDirectionOutput(suggestions=retained)


RoleSource = Annotated[str, Field(min_length=1, max_length=400, pattern=r"\S")]


class DiscoveryRoleInput(ContractModel):
    evidence: tuple[RoleSource, ...] = Field(max_length=20)
    preferences: tuple[RoleSource, ...] = Field(max_length=10)


class DiscoveryRoleSuggestion(ContractModel):
    title: str = Field(min_length=1, max_length=200)
    source: int = Field(ge=0, le=29)


class DiscoveryRoleOutput(ContractModel):
    roles: tuple[DiscoveryRoleSuggestion, ...] = Field(max_length=10)

    def grounded_in(self, sources: tuple[str, ...]) -> DiscoveryRoleOutput:
        retained: dict[str, DiscoveryRoleSuggestion] = {}
        for item in self.roles:
            title = " ".join(unicodedata.normalize("NFKC", item.title).split())
            term = title.casefold()
            if (
                item.source >= len(sources)
                or not sources[item.source].strip()
                or not re.fullmatch(r"[\w .+#'’-]{2,60}", term)
                or not re.search(r"[^\W\d_]", term)
                or re.search(r"\d(?:[ .-]*\d){6}", term)
                or re.search(r"\b(?:https?\b|www\.|[\w-]+\.(?:com|net|org|io|fr|eu)\b)", term)
            ):
                continue
            retained.setdefault(term, DiscoveryRoleSuggestion(title=title, source=item.source))
        return DiscoveryRoleOutput(roles=tuple(retained.values()))


class CapabilityProvenance(ContractModel):
    model_version: str = Field(min_length=1, max_length=200)
    prompt_version: str = Field(min_length=1, max_length=100)
    provider_attempts: int = Field(default=1, ge=1, le=3)
    latency_ms: int = Field(default=0, ge=0)
    input_units: int | None = Field(default=None, ge=0)
    output_units: int | None = Field(default=None, ge=0)


class ProviderOutput(ContractModel):
    output_schema_version: str = Field(pattern=r"^\d+\.\d+$")
    output: dict[str, JsonValue]
    provenance: CapabilityProvenance


class CapabilityResult(ProviderOutput):
    capability_id: str
    capability_version: str


class CapabilityGateway(Protocol):
    def ready(self) -> bool: ...

    def invoke(
        self, capability_id: str, invocation: CapabilityInvocation, idempotency_key: str
    ) -> ProviderOutput: ...


class InvocationQuota(Protocol):
    def consume(self, account: AccountContext, capability_id: str) -> int | None: ...


class PermissionDenied(Exception):
    pass


class UnsupportedCapability(Exception):
    pass


class CapabilityUnavailable(Exception):
    pass


class CapabilityInputInvalid(Exception):
    pass


class ProviderResponseInvalid(Exception):
    pass


class QuotaExceeded(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after_seconds = retry_after_seconds


class InvokeCapability:
    def __init__(
        self,
        gateway: CapabilityGateway,
        versions: Mapping[str, str],
        quota: InvocationQuota | None = None,
    ) -> None:
        self._gateway = gateway
        self._versions = versions
        self._quota = quota

    def execute(
        self,
        account: AccountContext,
        capability_id: str,
        invocation: CapabilityInvocation,
        idempotency_key: str,
    ) -> CapabilityResult:
        if "ai:invoke" not in account.scopes:
            raise PermissionDenied
        version = self._versions.get(capability_id)
        if (
            version is None
            or invocation.capability_version != version
            or invocation.input_schema_version != version
        ):
            raise UnsupportedCapability
        if self._quota is not None:
            retry_after = self._quota.consume(account, capability_id)
            if retry_after is not None:
                raise QuotaExceeded(retry_after)
        output = self._gateway.invoke(capability_id, invocation, idempotency_key)
        if output.output_schema_version != version:
            raise CapabilityUnavailable
        return CapabilityResult(
            capability_id=capability_id,
            capability_version=version,
            **output.model_dump(),
        )
