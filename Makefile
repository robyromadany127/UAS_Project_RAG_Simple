.PHONY: up down vps-up vps-down logs status test

up:
	docker compose up -d --build

down:
	docker compose down

vps-up:
	docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d --build

vps-down:
	docker compose -f docker-compose.yml -f docker-compose.vps.yml down

logs:
	docker compose logs -f --tail=100

status:
	docker compose ps

test:
	cd gateway && go test -v ./...
	python -m py_compile nlp-engine/main.py nlp-engine/engine.py nlp-engine/nlp_pipeline.py nlp-engine/vector_store.py
