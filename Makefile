# Experiment housekeeping. Training output is disposable; the research record
# (results.tsv, hypotheses.tsv, knowledge/) is preserved across branch switches
# by program.md, so removing it requires FORCE=1.

TRAIN_LOG ?= /tmp/train-run.log
PLOT ?= losses.svg

.PHONY: help guard-force clean-logs clean-records clean-experiments

help:
	@echo "clean-logs         remove disposable run output ($(PLOT), run*.log, run*.svg, $(TRAIN_LOG))"
	@echo "clean-records      remove the research record (results.tsv, hypotheses.tsv, knowledge/) [FORCE=1]"
	@echo "clean-experiments  remove everything above [FORCE=1]"

guard-force:
ifneq ($(FORCE),1)
	@echo "refusing to delete the research record; rerun with FORCE=1" >&2
	@exit 1
endif

clean-logs:
	rm -f $(PLOT) run*.log run*.svg $(TRAIN_LOG)
	@echo "removed disposable run output"

clean-records: guard-force
	rm -f results.tsv hypotheses.tsv
	rm -rf knowledge
	@echo "removed results.tsv, hypotheses.tsv, knowledge/"

clean-experiments: guard-force clean-logs clean-records
