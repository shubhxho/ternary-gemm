# Developer shortcuts. Everything here is also what CI runs.
CARGO ?= cargo
PY ?= python3

# make langs [ZIG=... MOJO=... JULIA=... FUTHARK=... PYTHON=...]: other-language ports vs the Rust vectors
.PHONY: langs lang-vectors
.PHONY: all check fmt fmt-check clippy test doc compile-check latency-cpu bench bench-ab bench-smoke hooks deny msrv fuzz latency-json compare results-validate roofline autotune sde-test clean

all: check

check: fmt-check clippy test doc

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all --check

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

test:
	$(CARGO) test --release --all-targets

doc:
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --no-deps --lib

# Needs libnvrtc on LD_LIBRARY_PATH and PTXAS=/path/to/ptxas (pip wheels work, see README).
compile-check:
	$(CARGO) run --release --bin compile_check

# Signal-model latency on the CPU (no GPU needed); writes results/<time>-cpu-latency.*
latency-cpu:
	./scripts/latency_cpu.sh

# CPU latency as a schema-validated JSON document (pinned to core $(CORE), default 2).
CORE ?= 2
latency-json:
	mkdir -p results
	taskset -c $(CORE) $(CARGO) run --release --bin latency -- --cpu-only --energy --json results/latency-$$(date +%Y%m%d-%H%M%S).json

# make compare BASE=results/a.json NEW=results/b.json [THRESHOLD=0.10]
THRESHOLD ?= 0.10
compare:
	$(PY) scripts/compare_results.py compare $(BASE) $(NEW) --threshold $(THRESHOLD)

results-validate:
	$(PY) scripts/compare_results.py validate results/*.json

# Roofline projections and modelled launch configs (no GPU needed). ARCH=sm_120 by default.
ARCH ?= sm_120
roofline:
	$(CARGO) run --release --bin roofline -- $(ARCH)

# Autotune on the local GPU (fails without one).
autotune:
	$(CARGO) run --release --bin autotune -- --out results/$$(date +%Y%m%d-%H%M%S)-autotune --cache results/tune-cache.csv

# Interleaved CPU latency A/B of the working tree against BASE (default origin/main):
# results/<time>-ab/summary.md with median p50/p99 and the run-to-run spread.
BASE ?= origin/main
bench-ab:
	./scripts/bench_cpu_ab.sh $(BASE)

# What the CI bench-smoke job runs (each criterion bench once, short latency run, schema check).
bench-smoke:
	$(CARGO) bench --features avx512 --bench cpu -- --test
	$(CARGO) run --release --features avx512 --bin latency -- --cpu-only --skip-reference --iters 2000 --warmup 200 --json target/bench-smoke.json
	$(PY) scripts/compare_results.py validate target/bench-smoke.json

# The CI "sde" job locally: AVX-512 kernel tests under Intel SDE (SDE_PATH = extracted SDE dir).
sde-test:
	TERNARY_REQUIRE_AVX512=1 CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$(SDE_PATH)/sde64 -spr --" $(CARGO) test --release --features avx512 --lib -- cpu_lanes mlp
	TERNARY_REQUIRE_AVX512=1 CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$(SDE_PATH)/sde64 -spr --" $(CARGO) test --release --features avx512 --test mlp

# Full GPU benchmark (fails without a GPU).
bench:
	./scripts/bench.sh

deny:
	$(CARGO) deny check

msrv:
	$(CARGO) +1.88 build --all-targets --locked

hooks:
	git config core.hooksPath scripts/hooks
	@echo "pre-commit hook installed (scripts/hooks/pre-commit)"

fuzz: ## run every fuzz target for FUZZ_SECS (default 60) seconds (nightly + cargo-fuzz)
	cd fuzz && for t in tgm_parse pack_roundtrip quantize_simd lanes_kernel; do cargo +nightly fuzz run $$t -- -max_total_time=$${FUZZ_SECS:-60} || exit 1; done

clean:
	$(CARGO) clean

lang-vectors:
	$(CARGO) run --release --example lang_vectors

langs:
	scripts/langs_check.sh
