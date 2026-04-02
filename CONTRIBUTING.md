# Contributing to NVIDIA Nemotron 3 Super Demos

Thanks for your interest in contributing! Here's how to get started.

## Development Setup

```bash
# 1. Fork and clone the repo
git clone https://github.com/<your-username>/NVIDIA-Nemotron-3-Super.git
cd NVIDIA-Nemotron-3-Super

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your environment
cp .env.example .env
# Edit .env and add your NVIDIA_API_KEY
```

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests must pass before submitting a PR. The CI pipeline runs tests automatically on every push and pull request.

## Project Structure

- `app.py`, `cli.py`, `comparison.py`, `dashboard.py` — Main application entry points
- `api_server.py` — FastAPI REST server
- `shared/` — Reusable client, helpers, and theme (import from here, don't duplicate)
- `adaptive-router/`, `budget-sweep/`, `tool-calling/`, `model-comparison/` — Feature-specific demos
- `tests/` — Unit tests

## Guidelines

- **Use the shared module.** Import theme, client, and helpers from `shared/` rather than duplicating code.
- **Add tests.** New features should include tests in the `tests/` directory.
- **Follow existing patterns.** Look at how existing demos are structured before adding new ones.
- **Keep dependencies minimal.** If you need a new package, justify it in your PR description.
- **One feature per PR.** Keep pull requests focused and reviewable.

## Submitting Changes

1. Create a feature branch from `main`
2. Make your changes
3. Run the test suite and ensure it passes
4. Submit a pull request with a clear description of what and why

## Reporting Issues

Open an issue on GitHub with:
- What you expected to happen
- What actually happened
- Steps to reproduce
- Your Python version and OS
