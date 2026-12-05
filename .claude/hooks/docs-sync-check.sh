#!/usr/bin/env bash
# Stop hook: when code, config or results changed but the docs did not,
# keep Claude working and ask it to run the documentation agents.
#
# Change set = uncommitted files + files in commits made since the last sync.
# The last sync commit is stored in .claude/state/docs-synced-ref (not in Git).
# The same change set never blocks twice, so Claude can always stop eventually.

set -u

input="$(cat)"
root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
cd "$root" || exit 0

state_dir=".claude/state"
ref_file="$state_dir/docs-synced-ref"
seen_file="$state_dir/docs-sync-last-block"
mkdir -p "$state_dir"

head="$(git rev-parse HEAD 2>/dev/null)" || exit 0
[ -f "$ref_file" ] || echo "$head" > "$ref_file"
synced_ref="$(cat "$ref_file")"
git cat-file -e "$synced_ref^{commit}" 2>/dev/null || synced_ref="$head"

changed="$(
  {
    git status --porcelain --untracked-files=all | sed -E 's/^.{3}//; s/.* -> //'
    git diff --name-only "$synced_ref" HEAD
  } | sort -u
)"
[ -n "$changed" ] || exit 0

docs_re='^(README\.md|SUNUM\.md|docs/|reports/)'
trigger_re='^(backend/|frontend/src/|training/|tools/|\.claude/agents/|setup\.sh|start\.sh)'
results_re='^training/(results/|configs/)'

triggers="$(printf '%s\n' "$changed" | grep -E "$trigger_re" | grep -vE '__pycache__|\.pyc$')"
docs="$(printf '%s\n' "$changed" | grep -E "$docs_re")"

if [ -z "$triggers" ]; then
  exit 0
fi

if [ -n "$docs" ]; then
  echo "$head" > "$ref_file"
  exit 0
fi

fingerprint="$(printf '%s\n' "$triggers" | shasum | cut -d' ' -f1)"
if [ -f "$seen_file" ] && [ "$(cat "$seen_file")" = "$fingerprint" ]; then
  exit 0
fi
echo "$fingerprint" > "$seen_file"

list="$(printf '%s\n' "$triggers" | head -15 | sed 's/^/  - /')"

if printf '%s\n' "$triggers" | grep -qE "$results_re"; then
  steps="1. experiment-analyst ajanını çalıştır ve yeni sonuçları yorumlat.
2. docs-tr ajanını analizin sonucuyla çalıştır; README.md ve docs/ güncellensin.
3. cem-hoca-reporter ajanını çalıştır ve metni reports/cem-hoca/$(date +%Y-%m-%d).md dosyasına kaydettir.
4. work-auditor ajanıyla sayıların loglarla tuttuğunu denetlet."
else
  steps="1. docs-tr ajanını çalıştır; README.md ve docs/ bu değişikliklere göre güncellensin.
2. Değişiklik Cem Hoca'yı ilgilendiriyorsa cem-hoca-reporter ile reports/cem-hoca/$(date +%Y-%m-%d).md dosyasını güncelle.
3. work-auditor ajanıyla dokümanların doğruluğunu denetlet."
fi

reason="Otomatik doküman kontrolü: kod/config/sonuç dosyaları değişti ama README, SUNUM, docs/ veya reports/ değişmedi.
Değişen dosyalar:
$list

Şunları sırayla yap:
$steps

Commit atma. Bitince kullanıcıya hangi dokümanların değiştiğini kısaca söyle.
Değişiklik doküman gerektirmiyorsa (ör. küçük refactor) bunu kullanıcıya tek cümleyle söyleyip dur; bu kontrol aynı değişiklik için tekrar engellemez."

jq -n --arg r "$reason" '{decision: "block", reason: $r}'
