# Trusted ECM signers

This directory holds Ed25519 public keys (PEM format, `.pub` files) that
this bridge will accept signatures from when `aeros ecm install` runs.

To add a new signer:
1. The author runs `aeros ecm key generate --name <author>` on their dev box.
2. They send you the resulting `~/.aeros/keys/<author>.key.pub` file.
3. You copy it here as `<author>.pub`.

To enforce signature checks (refuse unsigned or untrusted packages):

```bash
export AEROS_REQUIRE_SIGNED_ECM=1
```

Without this env var the bridge runs in legacy mode — unsigned packages
warn-and-continue. Tampered signatures (wrong digest, forged crypto)
always reject regardless of mode.
