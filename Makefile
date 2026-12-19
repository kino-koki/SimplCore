.PHONY: check gate state deliverables ci-equiv serve docker k8s-validate install-ci wheel sbom clean
check:
	python -m compileall -q .
	python simplcore/core/tests/test_smm_self_evolution.py
gate:
	python scripts/production_readiness_gate.py --out docs/PRODUCTION_READINESS.json
state:
	python scripts/repo_state.py
	python scripts/repo_state.py --check
deliverables:
	python scripts/verify_deliverables.py --quick
ci-equiv:
	python scripts/check_ci_equiv.py
	python scripts/check_ci_equiv.py --check
serve:
	python scripts/serve.py --config simplcore/production/defaults.json
k8s-validate:
	python -c "import yaml,glob; [list(yaml.safe_load_all(open(f))) for f in glob.glob('deploy/k8s/*.yaml')]; print('k8s yaml OK')"
	python -c "import yaml; yaml.safe_load(open('docker-compose.yml')); yaml.safe_load(open('deploy/ci/ci.yml')); print('compose/CI yaml OK')"
install-ci:
	bash scripts/install_ci.sh
wheel:
	@tmp=$$(mktemp -d); mkdir -p dist; \
	tar cf - --exclude=.git --exclude=runs --exclude=__pycache__ --exclude=build --exclude=dist . | (cd $$tmp && tar xf -); \
	(cd $$tmp && python setup.py -q bdist_wheel --dist-dir "$(CURDIR)/dist"); \
	rm -rf $$tmp; ls -lh dist/*.whl
sbom:
	python scripts/make_sbom.py --wheel "$$(ls dist/*.whl | head -1)" --out docs/SBOM.json
docker:
	docker build -t simplcore:1.0.0 .
	docker compose config -q
clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
