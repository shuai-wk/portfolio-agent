from app.config import get_settings
from app.schema import SCHEMA_VERSION, migrate_schema


def main() -> None:
    settings = get_settings()
    migrate_schema(
        settings.database_url,
        embedding_dim=settings.embedding_dim,
        default_tenant_id=settings.default_tenant_id,
        default_tenant_slug=settings.default_tenant_slug,
        default_tenant_name=settings.default_tenant_name,
    )
    print(f"Applied database schema version {SCHEMA_VERSION}")


if __name__ == "__main__":
    main()
