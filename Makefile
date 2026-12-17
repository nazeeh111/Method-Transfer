PYTHON ?= python3

.PHONY: test replay isolated verify analyze audit bundle paper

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
	$(PYTHON) -m donor.reference --verify

audit:
	$(PYTHON) -m scripts.check_panel
	$(PYTHON) -m scripts.check_followups
	$(PYTHON) -m mt.rebuild --check

analyze:
	$(PYTHON) -m mt.rebuild

bundle:
	$(PYTHON) scripts/package_recipient.py --replay

paper:
	$(PYTHON) paper/build.py
