# crowdsim -- build, test and regenerate the sample outputs.
#
#   make              build with OpenMP (all cores)
#   make single       build without OpenMP (one thread; identical numbers)
#   make OMP=         same as `make single` (e.g. Apple clang, which has no OpenMP)
#   make test         unit tests
#   make check        tests + Day 6 replay + config-file check
#   make samples      regenerate results/*.txt and days/day06_posterior.txt
#   make format       clang-format the source

CC     ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -pedantic
OMP    ?= -fopenmp
LDLIBS  = -lm

crowdsim: crowdsim.c
	$(CC) $(CFLAGS) $(OMP) -o $@ $< $(LDLIBS)

single: crowdsim.c
	$(CC) $(CFLAGS) -o crowdsim $< $(LDLIBS)

test: crowdsim
	./crowdsim --mode test

check-config: crowdsim
	./crowdsim --dump-config | diff -u days/day06.cfg - && echo "days/day06.cfg matches the built-in config"

check: test check-config
	./crowdsim --mode replay

samples: crowdsim
	./crowdsim --mode test > results/test.txt
	./crowdsim --mode replay > results/replay.txt
	./crowdsim --mode prior > results/prior.txt
	./crowdsim --mode calibrate --save days/day06_posterior.txt > results/calibrate.txt
	./crowdsim --mode optimise > results/optimise.txt
	./crowdsim --mode optimise --posterior days/day06_posterior.txt > results/optimise_posterior.txt
	./crowdsim --mode sensitivity > results/sensitivity.txt
	./crowdsim --config days/example_lighthouse.cfg --mode optimise > results/example_lighthouse.txt

format:
	clang-format -i crowdsim.c

clean:
	rm -f crowdsim

.PHONY: single test check-config check samples format clean
