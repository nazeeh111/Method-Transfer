PYTHON ?= python3

.PHONY: test replay isolated verify analyze paper

test:
	$(PYTHON) -m pytest -q

replay:
	$(PYTHON) -m mt.replay

isolated:
	PYTHON="$(PYTHON)" sh scripts/replay-clean.sh

verify:
	$(PYTHON) scripts/receipts.py
	$(PYTHON) -m donor.verify

analyze:
	$(PYTHON) -m mt.rebuild

paper:
	$(PYTHON) paper/build.py
