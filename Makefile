# Experiment housekeeping. Training output is disposable. Pipeline results and
# standalone research-preparation artifacts are preserved across branch
# switches, so removing either record requires FORCE=1.

TRAIN_LOG ?= /tmp/train-run.log
PLOT ?= losses.svg
GRAPH ?= knowledge-graph.json

.PHONY: help guard-force clean-logs clean-results clean-preparation clean-records clean-experiments clean-graph

help:
	@echo "clean-logs         remove disposable run output ($(PLOT), run*.log, run*.svg, $(TRAIN_LOG))"
	@echo "clean-results      remove the pipeline record (results.tsv) [FORCE=1]"
	@echo "clean-preparation  remove preparation artifacts (hypotheses.tsv, knowledge/) [FORCE=1]"
	@echo "clean-records      remove pipeline and preparation records [FORCE=1]"
	@echo "clean-experiments  remove everything above [FORCE=1]"
	@echo "clean-graph        remove cumulative knowledge graph ($(GRAPH)) [FORCE=1]"

guard-force:
ifneq ($(FORCE),1)
	@echo "refusing to delete preserved records; rerun with FORCE=1" >&2
	@exit 1
endif

clean-logs:
	rm -f $(PLOT) run*.log run*.svg $(TRAIN_LOG)
	@echo "removed disposable run output"

clean-results: guard-force
	rm -f results.tsv
	@echo "removed results.tsv"

clean-preparation: guard-force
	rm -f hypotheses.tsv
	rm -rf knowledge
	@echo "removed hypotheses.tsv, knowledge/"

clean-records: guard-force clean-results clean-preparation

clean-experiments: guard-force clean-logs clean-records

clean-graph: guard-force
	rm -f $(GRAPH)
	@echo "removed cumulative knowledge graph ($(GRAPH))"
