# Tests Directory

# Tests Directory

This directory contains unit tests and integration tests for the framework.

## Test Categories:
- `unit/` - Unit tests for individual components
- `integration/` - Integration tests for complete workflows
- `performance/` - Performance and benchmark tests

## Running Tests:
```bash
# Run all tests
python -m pytest tests/

# Run specific test category
python -m pytest tests/unit/
python -m pytest tests/integration/

# Run with coverage
python -m pytest tests/ --cov=polaris_ml
```
