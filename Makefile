.PHONY: setup run test benchmark docker-run clean

setup:
	uv sync --frozen

run:
	uv run apms run --accounts 50 --days 504 --adversarial

test:
	uv run pytest

benchmark:
	uv run apms benchmark --accounts 50 --days 504

docker-run:
	docker build -t apms-yubi:latest .
	docker run --rm apms-yubi:latest

clean:
	rm -rf .pytest_cache .hypothesis output dist build
