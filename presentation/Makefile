.PHONY: all slides abstract clean

all: slides abstract

slides:
	latexmk -pdf slides.tex

abstract:
	latexmk -pdf graphical_abstract.tex

clean:
	latexmk -C
