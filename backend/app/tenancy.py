from dataclasses import dataclass
from uuid import UUID

DEFAULT_TENANT_ID = UUID("00000000-0000-0000-0000-000000000001")
DEFAULT_TENANT_SLUG = "portfolio"
DEFAULT_TENANT_NAME = "Portfolio Agent"


@dataclass(frozen=True, slots=True)
class TenantContext:
    tenant_id: UUID
    tenant_slug: str

    def __post_init__(self) -> None:
        if not str(self.tenant_slug).strip():
            raise ValueError("tenant_slug must not be empty")


@dataclass(frozen=True, slots=True)
class VisitorContext:
    tenant: TenantContext
    visitor_id: UUID
    token_hash: str
