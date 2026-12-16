PYTHON ?= python3

.PHONY: test replay isolated verify analyze audit paper

test:
	$(PYTHON) -m pytest -q

replay:
	$(PYTHON) -m mt.replay

isolated:
	PYTHON="$(PYTHON)" sh scripts/replay-clean.sh

verify:
	$(PYTHON) scripts/receipts.py
	$(PYTHON) -m mt.manifest --verify
	$(PYTHON) -m donor.verify

audit:
	$(PYTHON) -m scripts.check_panel
	$(PYTHON) -m mt.rebuild --check

analyze:
	$(PYTHON) -m mt.rebuild

paper:
	$(PYTHON) paper/build.py
