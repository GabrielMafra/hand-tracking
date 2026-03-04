# Commands Reference

> All commands use `~/.local/bin/uv` (installed locally, not on PATH by default).
> Run them from the project root: `~/Documents/workdir/hand-tracking/`

---

## Setup

```bash
# First time only — install all dependencies and build the package
~/.local/bin/uv sync
```

---

## Run the App

```bash
# Normal mode — opens OpenCV preview window, dispatches key events to Photos.app
~/.local/bin/uv run hand-tracking
```

Press **`q`** in the preview window to quit cleanly.

---

## Debug Mode

```bash
# Run with Python's built-in verbose tracing (imports + calls)
~/.local/bin/uv run python -v -m hand_tracking.main

# Or use the -X dev flag for extra runtime warnings (deprecations, resource leaks)
~/.local/bin/uv run python -X dev -m hand_tracking.main

# Pipe stderr to a log file while still seeing the OpenCV window
~/.local/bin/uv run hand-tracking 2>debug.log
```

The OpenCV window already shows debug overlays at runtime:
- **Cyan box** — Active Zone boundary (central 80% of frame)
- **Green skeleton** — EMA-smoothed landmarks
- **Bottom-left text** — smoothed wrist position in screen-space `(x, y)`
- **"Filter RESET"** label — shown when the EMA state resets after hand is lost >5 frames

---

## Tests

```bash
# Run all unit tests (no webcam required)
~/.local/bin/uv run pytest tests/unit/ -v

# Run a single test file
~/.local/bin/uv run pytest tests/unit/test_ema_filter.py -v

# Run a single test by name
~/.local/bin/uv run pytest tests/unit/test_ema_filter.py::TestEMALandmarkFilter::test_reset_after_enough_missing_frames -v

# Run with output printed (useful for print-debugging inside tests)
~/.local/bin/uv run pytest tests/unit/ -v -s

# Run and stop on first failure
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
# Add a new runtime dependency
~/.local/bin/uv add some-package

# Add a dev-only dependency
~/.local/bin/uv add --dev some-package

# Show installed packages
~/.local/bin/uv pip list

# Upgrade all dependencies to latest allowed versions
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
| Debug (log to file) | `~/.local/bin/uv run hand-tracking 2>debug.log` |
