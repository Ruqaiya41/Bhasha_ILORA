.PHONY: install check test index eval readme app all

install:
	pip install -r requirements.txt

check:
	ruff check src/ scripts/ tests/ app.py build_index.py evaluate.py
	mypy src/ scripts/ app.py build_index.py evaluate.py

test:
	python scripts/check_chunks.py
	python -m unittest discover -s tests -t . -v

index:
	python build_index.py

eval:
	python evaluate.py

readme:
	python scripts/gen_audit.py
	python scripts/gen_ledger.py
	python scripts/render_readme_eval.py

app:
	python app.py

all: check test index eval readme
	python scripts/final_audit.py
