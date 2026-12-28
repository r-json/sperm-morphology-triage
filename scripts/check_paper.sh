#!/usr/bin/env bash
# Pre-submission checks for paper/ (skill latex-conference-paper). Usage: check_paper.sh [jobname]
# PAGE_LIMIT counts every page; PAGE_LIMIT_BODY (references excluded) needs a manual look at the
# page where the references start, which this script prints.
set -uo pipefail
cd "$(dirname "$0")/../paper"
job="${1:-main}"; log="$job.log"; pdf="$job.pdf"; fail=0
[[ -f "$log" && -f "$pdf" ]] || { echo "build $job first"; exit 2; }
echo "== undefined / multiply defined"
grep -nE 'undefined|multiply defined' "$log" && fail=1
echo "== overfull hbox >= 1pt"
grep -nE 'Overfull \\hbox \([1-9][0-9]*(\.[0-9]+)?pt too wide' "$log" && fail=1
echo "== pages"
pages=$(pdfinfo "$pdf" | awk '/^Pages:/{print $2}'); echo "pages=$pages limit=${PAGE_LIMIT:-unset} body_limit=${PAGE_LIMIT_BODY:-unset}"
[[ -n "${PAGE_LIMIT:-}" && "$pages" -gt "$PAGE_LIMIT" ]] && fail=1
if [[ -n "${PAGE_LIMIT_BODY:-}" ]]; then
  ref_page=$(for p in $(seq 1 "$pages"); do pdftotext -f "$p" -l "$p" "$pdf" - | grep -cE '^(References|REFERENCES|R ?EFERENCES)$' >/dev/null && { echo "$p"; break; }; done)
  echo "references start on page ${ref_page:-?} (body limit $PAGE_LIMIT_BODY; check by hand that the body ends by then)"
  [[ -n "$ref_page" && "$ref_page" -gt $((PAGE_LIMIT_BODY + 1)) ]] && fail=1
fi
echo "== fonts not embedded / Type 3"
pdffonts "$pdf" | awk 'NR>2 && $(NF-4)!="yes"{print; bad=1} END{exit bad}' || fail=1
pdffonts "$pdf" | grep -n 'Type 3' && fail=1
echo "== open VERIFY markers in sources"
grep -rn '\\verify{' main.tex chapters/ || true
echo "== metadata"; pdfinfo "$pdf" | grep -E '^(Title|Author|Subject|Keywords):'
command -v chktex >/dev/null && chktex -q -n1 -n8 chapters/*.tex | head -50
exit $fail
