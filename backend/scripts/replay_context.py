"""Read one saved prompt locally without querying the model or exposing a visitor API."""

import argparse
import json
from uuid import UUID

from app.config import get_settings
from app.tenant_store import TenantStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visitor-id", type=UUID, required=True)
    parser.add_argument("--conversation-id", type=UUID, required=True)
    parser.add_argument("--request-id", type=UUID, required=True)
    parser.add_argument("--show-prompt", action="store_true", help="Include private prompt text")
    args = parser.parse_args()
    settings = get_settings()
    store = TenantStore(settings.database_url, settings.default_tenant_id)
    trace = store.get_context_trace(args.conversation_id, args.visitor_id, str(args.request_id))
    if not trace:
        raise SystemExit("Trace unavailable for that visitor and conversation.")
    if not args.show_prompt:
        del trace["context_snapshot"]
    print(json.dumps(trace, default=str, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
