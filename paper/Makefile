.PHONY: all numbers pdf supplementary submission check clean

all: numbers pdf

numbers:
	cd .. && python scripts/results_numbers.py --latex paper/generated

supp-artifacts: numbers
	cd .. && python scripts/build_supplementary_artifacts.py

pdf:
	latexmk main.tex

supplementary: supp-artifacts
	latexmk supplementary.tex
submission: numbers
	latexmk -pretex='\def\SUBMISSION{1}' -jobname=main-submission main.tex
check: all
	cd .. && python scripts/results_numbers.py --check paper/generated
	PAGE_LIMIT_BODY=24 bash ../scripts/check_paper.sh main
clean:
	latexmk -C
