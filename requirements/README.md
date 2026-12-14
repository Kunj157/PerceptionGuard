# Requirements

| File | Used by | Contents |
|---|---|---|
| `dashboard.txt` | Docker image | Streamlit dashboard only |
| `gate.txt` | CI gate, local evaluation | CPU torch, ultralytics, data download |
| `dev.txt` | CI tests and lint, local development | dashboard + test, lint, type and audit tools |

The `.txt` files are locks with hashes. Edit the `.in` file, then regenerate the locks with
[uv](https://docs.astral.sh/uv/):

```bash
COMMON="--python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes"
uv pip compile requirements/gate.in -o requirements/gate.txt $COMMON \
    --index-strategy unsafe-best-match --emit-index-url
uv pip compile requirements/dashboard.in -o requirements/dashboard.txt $COMMON
uv pip compile requirements/dev.in -o requirements/dev.txt $COMMON
```

Install with `pip install --require-hashes -r requirements/<file>.txt`.
