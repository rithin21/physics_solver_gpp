#!/usr/bin/env bash
# Retrain + evaluate the case GNN on one dataset-growth step.
#   bash logs/dataset_steps/run_step.sh step1_text
# Inputs:  ../dataset_export_steps/<step>/cases_v2.jsonl, splits.json
# Outputs: data/eval_steps/<step>/, data/cases/steps/case_gnn_<step>.pt, logs/dataset_steps/<step>_*.log
set -e
step=$1
src="../dataset_export_steps/$step"
log="logs/dataset_steps/$step"
python -m scripts.replay_validate "$src/cases_v2.jsonl" > "${log}_replay.log" 2>&1
python -m scripts.build_eval_sets --cases "$src/cases_v2.jsonl" --splits "$src/splits.json" --out-dir "data/eval_steps/$step" > "${log}_evalsets.log" 2>&1
python -m scripts.train_case_gnn --cases "$src/cases_v2.jsonl" --eval-dir "data/eval_steps/$step" \
  --output "data/cases/steps/case_gnn_$step.pt" --graph-output "data/cases/steps/wl_case_graph_$step.json" > "${log}_train.log" 2>&1
python -m scripts.evaluate_case_graph --cases "$src/cases_v2.jsonl" --eval-dir "data/eval_steps/$step" \
  --model "data/cases/steps/case_gnn_$step.pt" > "${log}_evaluate.log" 2>&1
echo "done $step"
