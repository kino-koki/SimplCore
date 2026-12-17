.PHONY: check gate serve docker k8s-validate install-ci clean
check:
	python -m compileall -q .
	python simplcore/core/tests/test_smm_self_evolution.py
gate:
	python scripts/production_readiness_gate.py --out docs/PRODUCTION_READINESS.json
serve:
	python scripts/serve.py --config simplcore/production/defaults.json
k8s-validate:
	python -c "import yaml,glob; [list(yaml.safe_load_all(open(f))) for f in glob.glob('deploy/k8s/*.yaml')]; print('k8s yaml OK')"
	python -c "import yaml; yaml.safe_load(open('docker-compose.yml')); yaml.safe_load(open('deploy/ci/ci.yml')); print('compose/CI yaml OK')"
install-ci:
	bash scripts/install_ci.sh
docker:
	docker build -t simplcore:1.0.0 .
	docker compose config -q
clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
