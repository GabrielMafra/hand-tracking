# Commands Reference

> All commands use `~/.local/bin/uv` (installed locally — not on PATH by default).
> Run them from the project root: `~/Documents/workdir/hand-tracking/`

---

## Setup

```bash
# First time only — install all dependencies and build the package
~/.local/bin/uv sync
```

The MediaPipe hand landmarker model (~15 MB) is downloaded automatically on first run.

---

## Run the App

```bash
~/.local/bin/uv run hand-tracking
```

Press **`q`** in the preview window to quit cleanly.

---

## Debug Mode

```bash
# Redirect stderr (MediaPipe logs) to a file while keeping the OpenCV window open
~/.local/bin/uv run hand-tracking 2>debug.log

# Extra runtime warnings (resource leaks, deprecation notices)
~/.local/bin/uv run python -X dev -m hand_tracking.main
```

**Debug overlay visible at runtime (no extra flag needed):**

| Element | Meaning |
|---|---|
| Cyan rectangle | Active Zone boundary (central 80% of frame) |
| Green skeleton | EMA-smoothed landmarks |
| Bottom-left text | Hand side (`Left`/`Right`) + smoothed wrist position |
| Top bar (cyan fill) | Open-palm hold progress |
| "Filter RESET" label | EMA state cleared after hand lost for >5 frames |

---

## Tests

```bash
# All unit tests (no webcam required)
~/.local/bin/uv run pytest tests/unit/ -v

# Single test file
~/.local/bin/uv run pytest tests/unit/test_ema_filter.py -v

# Single test by name
~/.local/bin/uv run pytest tests/unit/test_ema_filter.py::TestEMALandmarkFilter::test_reset_after_enough_missing_frames -v

# Show print output inside tests
~/.local/bin/uv run pytest tests/unit/ -v -s

# Stop on first failure
~/.local/bin/uv run pytest tests/unit/ -x
```

---

## Code Quality

```bash
# Lint and auto-fix imports/style
~/.local/bin/uv run ruff check src/ tests/ --fix

# Format code
~/.local/bin/uv run ruff format src/ tests/

# Type-check (strict mypy)
~/.local/bin/uv run mypy src/
```

---

## Dependency Management

```bash
# Add a runtime dependency
~/.local/bin/uv add some-package

# Add a dev-only dependency
~/.local/bin/uv add --dev some-package

# List installed packages
~/.local/bin/uv pip list

# Upgrade all dependencies
~/.local/bin/uv sync --upgrade
```

---

## Quick Reference

| Task | Command |
|---|---|
| Install deps | `~/.local/bin/uv sync` |
| Start app | `~/.local/bin/uv run hand-tracking` |
| All unit tests | `~/.local/bin/uv run pytest tests/unit/ -v` |
| Single test file | `~/.local/bin/uv run pytest tests/unit/test_ema_filter.py -v` |
| Lint + fix | `~/.local/bin/uv run ruff check src/ tests/ --fix` |
| Type check | `~/.local/bin/uv run mypy src/` |
| Debug log to file | `~/.local/bin/uv run hand-tracking 2>debug.log` |
