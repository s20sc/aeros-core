# ECM Registry

The ECM Registry is the authoritative catalog of published Embodied Capability Module packages. It supports publishing, versioning, search, and yanking.

## Publish

Use `ECMRegistry.publish()` to register a new package or a new version of an existing package.

```python
from aeros.marketplace.registry import ECMRegistry
from aeros.marketplace.models import ECMPackage, PricingModel, HardwareReqs
from aeros.marketplace.enums import CertificationTier, ECMLicense, PricingType

registry = ECMRegistry()

package = ECMPackage(
    package_id="my-pick-skill",
    name="Pick and Place Skill",
    version="1.2.0",
    author="robotics-corp",
    license=ECMLicense.APACHE_2,
    tier=CertificationTier.STANDARD,
    pricing=PricingModel(
        type=PricingType.PER_INVOCATION,
        price_per_invocation=Decimal("0.05"),
        monthly_quota=1000,
    ),
    hardware=HardwareReqs(
        actuators=("gripper",),
        sensors=("camera",),
        robot_models=("UR5", "UR10"),
        ros_distro="humble",
    ),
    contract={"type": "object", "properties": {"target": {"type": "string"}}},
    checksum="sha256:abc...",
    published_at="2026-04-10T00:00:00+00:00",
)

registry.publish(package)
```

### Duplicate Version Policy

If you attempt to publish the same `(package_id, version)` pair:

- **Same checksum**: accepted as idempotent (no-op).
- **Different checksum**: raises `DuplicateVersionError`.

## Search

`ECMRegistry.search()` accepts a `SearchQuery` and returns a paginated `SearchResult`.

```python
from aeros.marketplace.models import SearchQuery, HardwareReqs
from aeros.marketplace.enums import ECMLicense, CertificationTier
from decimal import Decimal

result = registry.search(SearchQuery(
    text="pick",                                    # name / description text match
    license=ECMLicense.APACHE_2,                    # license filter
    tier=CertificationTier.STANDARD,                # minimum tier
    max_price=Decimal("0.10"),                      # max price per invocation
    hardware_filter=HardwareReqs(robot_models=("UR5",)),  # hardware filter
    page=1,
    page_size=20,
))

for pkg in result.packages:
    print(pkg.name, pkg.version, pkg.pricing.price_per_invocation)
```

### Filter Reference

| Field | Type | Description |
|-------|------|-------------|
| `text` | `str` | Case-insensitive substring match on name and package_id |
| `license` | `ECMLicense \| None` | Exact license match |
| `tier` | `CertificationTier \| None` | Exact tier match |
| `max_price` | `Decimal \| None` | Maximum price per invocation |
| `hardware_filter` | `HardwareReqs \| None` | Robot model and ROS distro compatibility |
| `page` / `page_size` | `int` | Pagination controls |

## Versioning

Versions are compared using semantic versioning rules. `list_versions()` returns all non-yanked versions in ascending semver order.

```python
versions = registry.list_versions("my-pick-skill")
# -> ["1.0.0", "1.1.0", "1.2.0"]

latest = registry.get_latest("my-pick-skill")
# -> ECMPackage(version="1.2.0", ...)
```

## Yanking

Yanking marks a version as unsafe or deprecated. Yanked versions are excluded from search results and routing decisions.

```python
registry.yank("my-pick-skill", "1.0.0")
```

The yank operation is non-destructive — the package record is preserved with `yanked=True`. You can still retrieve it directly with `registry.get("my-pick-skill", "1.0.0")`.

## Thread Safety

`InMemoryRegistry` uses a `threading.Lock` to protect concurrent read/write operations. This makes it safe for multi-threaded test environments and single-node deployments.
