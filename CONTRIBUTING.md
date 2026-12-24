# Contributing to box-sizer

## Submit measured results

box-sizer's seat counts are estimates. Measured numbers from real boxes are the best way to check them.

The easiest way is the issue form:
**[Submit measured results](https://github.com/itsearakula/box-sizer/issues/new?template=submit-results.yml)**.

Please include:

- hardware
- model and quant
- engine and version
- context length (input tokens per request)
- concurrency
- prefill tok/s
- decode tok/s (say whether per request or aggregate)
- TTFT
- the measurement command and the output of [`bench/measure.py`](bench/measure.py)
- date of the measurement
- a source link, or "own measurement"

To measure:

```bash
python bench/measure.py --base-url http://localhost:8000/v1 --model <model> \
    --input-tokens 32000 --output-tokens 512 --concurrency 1 4 8 --hardware "<your box>"
```

You can also open a pull request that adds your measurement to `data/benchmarks.yaml`, with the same details and a source. Then run `./tools_sync_data.sh` and `pytest`. Please don't add numbers without a source, and don't include confidential data.

## Code changes

```bash
pip install -e ".[dev]"
pytest
```

The web calculator in `docs/` is a port of the Python engine. If you change the engine, keep `tests/test_web_parity.py` passing.
