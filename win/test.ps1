. "$PSScriptRoot\_common.ps1"
Run-Python -m pytest -q tests/test_safety.py tests/test_execution.py tests/test_features.py tests/test_fixes.py
