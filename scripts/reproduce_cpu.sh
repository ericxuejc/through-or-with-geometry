#!/usr/bin/env bash
# Level 1 reproduction: regenerate every result report, table and figure of the paper from the saved predictions
# (CPU only, about 10 minutes). Run from the repository root after placing the artifacts in runs/ and the benchmark
# files in data/ (see README). Outputs: results/validation/*.md, report/tables/*.tex, figures/*.
set -euo pipefail
cd "$(dirname "$0")/.."
export SOURCE_DATE_EPOCH=1764000000          # reproducible PDF metadata
L1=runs/human_facing/facing_labels_annotator_ddad3207171f.json
L2=runs/human_facing_v2/facing_labels_annotator_v212535b1a5a.json
LA=runs/human_facing_v3/facing_labels_annotator_v3A1b0b306e94.json
LB=runs/human_facing_v3/facing_labels_annotator_v3B6641efba2a.json
# preflight: every input must be present before anything is written (a report built from missing runs would be
# written as INCOMPLETE over the committed one)
missing=0
while read -r f; do [ -z "$f" ] || [ "$f" = runs/orient75/probes.json ] || [ -f "$f" ] || { echo "missing input: $f"; missing=$((missing + 1)); }; done < tools/artifacts_manifest.txt
for f in data/raw/viewspatial/eval/ViewSpatial-Bench.json data/viewpoint/3dsr.json \
         data/coco/annotations/instances_val2017.json data/raw/coco_val2017/000000080153.jpg; do
  [ -f "$f" ] || { echo "missing benchmark file: $f (run tools/prepare_benchmarks.py)"; missing=$((missing + 1)); }
done
command -v pdflatex > /dev/null || { echo "missing: pdflatex (needed for Figures 1 and 2)"; missing=$((missing + 1)); }
[ "$missing" -eq 0 ] || { echo "preflight failed: $missing missing inputs; nothing was written"; exit 1; }
# the public artifact archive carries no benchmark question text: put it back from the official file, rebuild the
# probe set, and check every artifact against its original md5 (tools/benchmark_text.py)
python3 tools/benchmark_text.py restore
mkdir -p results/validation report/tables figures
run() { echo "== $*"; python3 "$@"; }
run scripts/60_training_data.py report
run scripts/61_debiased_benchmark.py shortcut
run scripts/70_aux_readout.py report
run scripts/72_no_facing_labels.py report
run scripts/73_expert_intervention.py report
run scripts/74_human_facing.py report "$L1"
run scripts/75_readout_position.py report --labels "$L1"
run scripts/77_three_seeds.py
run scripts/80_entity_readout.py report
run scripts/81_derived_facing.py report
run scripts/82_second_backbone.py report
run scripts/83_3dsr_transfer.py report
run scripts/84_audits.py
run scripts/88_intervention_psd.py report
run scripts/89_label_prior.py
run scripts/95_posthoc_architecture.py
run scripts/96_per_seed.py
run scripts/97_cluster_boot.py
run scripts/98_fresh_facing.py report "$L2"
run scripts/99_multi_annotator.py report "$LA" "$LB"
run scripts/100_third_family.py report --model gemma3
run scripts/100_third_family.py report --model smolvlm2
run scripts/106_family_contrasts.py report --model gemma3
run scripts/106_family_contrasts.py report --model smolvlm2
run scripts/101_jointbdoe_shift.py report
run scripts/102_coordinate_audit.py
run scripts/103_error_correlation.py
run scripts/104_corrected_labels.py report
run scripts/105_audit_details.py
run scripts/107_permutation_sensitivity.py
run scripts/86_figures.py
run scripts/90_fig_overview.py
run scripts/91_fig_results.py
run scripts/92_tables.py
run scripts/93_fig_shortcut.py
run scripts/94_fig_geometry.py
echo "done: compare with the committed outputs, e.g. git status / git diff results report figures"
