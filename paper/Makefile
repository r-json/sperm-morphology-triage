.PHONY: all numbers pdf submission check clean
all: numbers pdf
numbers:
	cd .. && python scripts/results_numbers.py --latex paper/generated
pdf:
	latexmk main.tex
submission: numbers
	latexmk -pretex='\def\SUBMISSION{1}' -jobname=main-submission main.tex
check: all
	cd .. && python scripts/results_numbers.py --check paper/generated
	PAGE_LIMIT_BODY=6 bash ../scripts/check_paper.sh main
clean:
	latexmk -C
