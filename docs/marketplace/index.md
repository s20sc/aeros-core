# AEROS Marketplace — Overview

The AEROS Marketplace is the distribution layer for Embodied Capability Modules (ECMs). It enables robot operators to publish, discover, certify, invoke, and bill ECM packages via a governed API gateway.

## Architecture

```mermaid
graph TB
    Consumer["Consumer\n(robot / operator)"]
    GW["API Gateway\n(auth + rate limit + audit)"]
    Router["Skill Router\n(multi-factor scoring)"]
    Index["Capability Index\n(inverted index)"]
    Registry["ECM Registry\n(publish / search / yank)"]
    Cert["Certification Pipeline\n(BASIC / STANDARD / PREMIUM)"]
    Billing["Billing Engine\n(quota + invoicing)"]
    Analytics["Analytics Service\n(30-day rolling stats)"]

    Consumer -->|"handle(request)"| GW
    GW -->|"route(request)"| Router
    Router -->|"lookup(capability)"| Index
    Index -->|"candidates"| Router
    Router -->|"decision"| GW
    GW -->|"record_invocation"| Billing
    GW -->|"record_invocation"| Analytics
    Registry -->|"register package"| Index
    Cert -->|"certified package"| Registry
```

## Modules

| Module | File | Responsibility |
|--------|------|----------------|
| Registry | `registry.py` | Publish, search, yank ECM packages |
| Routing | `routing.py` | Multi-factor package selection |
| Gateway | `gateway.py` | Auth, rate limiting, audit trail |
| Certification | `certification.py` | Quality certification pipeline |
| Billing | `billing.py` | Quota enforcement and invoicing |
| Analytics | `analytics.py` | Invocation statistics (30-day window) |

## Quick Start

```python
from aeros.marketplace.registry import ECMRegistry
from aeros.marketplace.gateway import APIGateway, AuthService
from aeros.marketplace.models import APIKey, GatewayConfig

# Set up registry and publish a package
registry = ECMRegistry()
registry.publish(my_package)

# Set up gateway
auth = AuthService()
auth.register_key(APIKey(
    key_id="key-001",
    consumer_id="consumer-1",
    scopes=("invoke",),
    expires_at="2027-01-01T00:00:00+00:00",
    created_at="2026-01-01T00:00:00+00:00",
))
gw = APIGateway(config=GatewayConfig(), auth=auth)
response = gw.handle(request)
```

## Data Flow

1. **Publish**: Developer submits an ECM package to the registry. The certification pipeline runs schema validation, static analysis, and (for higher tiers) sandbox execution.
2. **Discover**: Consumers search the registry by text, hardware requirements, license, tier, and price.
3. **Invoke**: Consumer sends a `GatewayRequest`. The gateway authenticates the API key, checks rate limits, routes the request to the best-matching package, records billing, and writes an audit entry.
4. **Bill**: The billing engine tracks per-consumer invocation counts and monthly spend, enforcing per-package quotas.
5. **Observe**: The analytics service accumulates invocation events and computes rolling 30-day statistics (p99 latency, failure rate, top consumers).

## Documents in Reading Order

Read in this order to publish and consume ECMs via the Marketplace:

1. [Registry](registry.md) -- publish, search, and yank ECM packages; covers `ECMRegistry`, certification tiers, and the package schema
2. [Gateway](gateway.md) -- `APIGateway` with auth, rate limiting, routing, billing, and audit trail; covers how consumer requests are handled end-to-end
