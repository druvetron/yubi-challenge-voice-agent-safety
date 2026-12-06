IMAGE := yubi-voice-audit
PY    ?= python3
export PYTHONPATH := src

.PHONY: run test bench eval local docker-test docker-bench clean

# The one command: build the pinned image, run the tests, audit the sample day.
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

docker-test:
	docker run --rm $(IMAGE) python -m unittest discover -s tests -v

docker-bench:
	docker run --rm $(IMAGE) python -m voiceaudit bench

# Same pipeline without Docker (needs only Python >= 3.11, nothing to install).
local: test
	$(PY) -m voiceaudit run --data data/sample --out out

test:
	$(PY) -m unittest discover -s tests -v

bench:
	$(PY) -m voiceaudit bench

# Large labelled evaluation set on a seed that is not the sample's.
eval:
	$(PY) -m voiceaudit gen --out out/eval --seed 777 --calls 20000 --violation-rate 0.25
	$(PY) -m voiceaudit run --data out/eval --out out/eval-result

clean:
	rm -rf out
