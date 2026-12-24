# `viam module reload` and `viam module upload` build module.tar.gz with this (meta.json "build"). The entrypoint,
# dist/run.sh, is made here: Viam's cloud build skips building when the entrypoint already exists in the source.
FILES = meta.json run.sh first_run.sh requirements.txt src task training policies dist

module.tar.gz: dist/run.sh
	tar czf $@ --exclude='__pycache__' $(FILES)

dist/run.sh:
	mkdir -p dist
	printf '#!/bin/bash\nexec "$$(dirname "$$0")/../run.sh" "$$@"\n' > $@
	chmod +x $@

.PHONY: test clean
test:
	python -m pytest tests -q
clean:
	rm -rf dist module.tar.gz
