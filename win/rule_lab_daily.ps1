# Tests the saved rules. Prints PASS or FAIL; changes nothing in the app.
. "$PSScriptRoot\_common.ps1"
Run-Python scripts/rule_lab_daily.py
