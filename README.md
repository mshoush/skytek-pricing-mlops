# Skytek Pricing MLOps

End-to-end MLOps stack for aircraft-parts pricing:

**ingestion → features → model routing → conformal intervals → serving → monitoring**

## Quick start

```bash
make setup      # install uv, Python 3.11, deps, .env
make verify     # offline end-to-end check, no Docker
make pipeline   # train + route + conformal + promote
make up         # 8-service Docker stack
```