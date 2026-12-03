.PHONY: check preflight replay arcade

# Fast, dependency-light gates suitable for a clean checkout and CI.
check:
	python3 -m py_compile scripts/preflight.py scripts/serve_replay.py scripts/validate_artifacts.py scripts/serve.py
	python3 scripts/validate_artifacts.py

preflight:
	python3 scripts/preflight.py

# Works with the committed evidence only; no simulator or checkpoint required.
replay:
	python3 scripts/serve_replay.py

# Requires the MuJoCo runtime and available policy artifacts.
arcade:
	python3 scripts/serve.py --port 8765
