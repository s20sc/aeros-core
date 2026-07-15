# API Gateway

The API Gateway is the single entry point for all external capability invocations. It enforces authentication, rate limiting, and records an immutable audit trail for every request.

## Request Lifecycle

```
Consumer → handle(GatewayRequest)
           │
           ├─ 1. Authenticate API key (AuthService)
           │        ↳ Invalid/expired → deny + audit entry
           │
           ├─ 2. Rate limit check (RateLimiter)
           │        ↳ Bucket empty → deny + audit entry
           │
           ├─ 3. Execute (mock routing)
           │
           ├─ 4. Record audit entry (success)
           │
           └─ Return GatewayResponse
```

## Authentication

API keys are managed by `AuthService`. Each key has:

- `key_id`: unique identifier (used as the lookup key)
- `consumer_id`: the consumer this key belongs to
- `scopes`: permitted operations (e.g. `"invoke"`, `"read"`)
- `rate_limit_override`: optional per-consumer rate cap (requests/minute)
- `expires_at`: ISO 8601 expiry timestamp; `None` means never expires

```python
from aeros.marketplace.gateway import APIGateway, AuthService
from aeros.marketplace.models import APIKey, GatewayConfig

auth = AuthService()
auth.register_key(APIKey(
    key_id="key-prod-001",
    consumer_id="robot-fleet-a",
    scopes=("invoke",),
    rate_limit_override=120,            # 120 req/min for this consumer
    expires_at="2027-01-01T00:00:00+00:00",
    created_at="2026-04-10T00:00:00+00:00",
))

gw = APIGateway(
    config=GatewayConfig(
        rate_limit_per_minute=60,
        rate_limit_burst=10,
        require_auth=True,
    ),
    auth=auth,
)
```

### Key Validation

`authenticate(key_id)` returns `None` when:

- The key does not exist in the store.
- The key's `expires_at` is in the past.

### Revoking Keys

```python
auth.revoke("key-prod-001")
```

## Rate Limiting

The gateway uses a **token bucket** algorithm:

- Each consumer gets a bucket with capacity equal to `burst` tokens.
- Tokens refill at `rate_per_minute / 60` tokens per second.
- Each request consumes one token. If the bucket is empty, the request is denied with `"rate limit exceeded"`.

Per-consumer overrides are applied when `APIKey.rate_limit_override` is set.

```python
from aeros.marketplace.gateway import RateLimiter

limiter = RateLimiter(rate_per_minute=60, burst=10)
allowed = limiter.is_allowed("consumer-1")  # True until bucket empty
limiter.reset("consumer-1")                 # Refill to burst capacity
```

## Audit Trail

Every request — successful or denied — produces a `GatewayAuditEntry`:

```python
entries = gw.get_audit_log(consumer_id="robot-fleet-a", limit=50)
for entry in entries:
    print(entry.timestamp, entry.outcome, entry.denial_reason)
```

### Audit Entry Fields

| Field | Description |
|-------|-------------|
| `request_id` | Matches the original `GatewayRequest.request_id` |
| `consumer_id` | Consumer identity |
| `capability` | Requested capability name |
| `routed_to` | Package id selected by router, or `None` |
| `outcome` | `"success"` or `"denied"` |
| `denial_reason` | Human-readable reason, or `None` on success |
| `latency_ms` | End-to-end gateway latency |
| `timestamp` | ISO 8601 UTC timestamp |

The audit log is bounded to 10,000 entries in memory (oldest entries are dropped when the limit is reached).

## Disabling Auth

For internal testing, set `require_auth=False` in `GatewayConfig`. The gateway will still attempt key lookup but will not reject requests with unknown keys.

```python
gw = APIGateway(config=GatewayConfig(require_auth=False))
```
