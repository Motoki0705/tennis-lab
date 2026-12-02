#3145のpilotを集計し、検証コードをdraft PRにしました。ブランチは `codex/parent-2750-issue-3145-primary`、HEADは `239f5827e930c8370074adb4fb5a1f37a10b0818` です。 [PR #3234](https://github.com/Motoki0705/tennis-lab/pull/3234)

- 台帳52件のうち取得14件（独立原典12件）、保留25件、除外13件。選定本文は独立出典11件・72章節・32,504 tokenです。取得原文のSHA-256を照合し、保留・除外資料の混入と学習ファイルがともに0件であることを確認しました。 [集計結果](https://github.com/Motoki0705/tennis-lab/blob/239f5827e930c8370074adb4fb5a1f37a10b0818/data/tennis_domain_corpus/pilot-3145-v1/collection-audit.json)
- 34必須セルのうち、収集段階の出典条件を満たしたのは10セルです。硬式の1セルはLSUの学内大会に限ったサービスレットです。標準硬式の規則を確定できる出典は未確認で、ソフトのJSTA公式解説も適用規則版が未確定です。 [LSU大会規則](https://www.lsu.edu/urec/programs/intramural-sports/im-rules/tennis-rules-2025.pdf) · [JSTA公式解説の配布元](https://jsta.or.jp/judge_tech/)
- 探索6回の実測は入力7,867,519 token（cache除外699,775）、出力97,129 token、実行時間の合計2,391秒です。選定本文1 tokenあたりのcache除外入力は21.53 tokenでした。請求額と知識IDあたりの費用は算出不能です。調整を含む集計は、このターンの終了記録を受けてローカルjobが更新します。 [探索費用](https://github.com/Motoki0705/tennis-lab/blob/239f5827e930c8370074adb4fb5a1f37a10b0818/data/tennis_domain_corpus/pilot-3145-v1/cost-collection.json)
- pytestは47件成功（追加5件）、pre-commitとpush前規約テスト4件も通過しました。PRのCIは起動済みです。

**拡張するなら、ソフトの正面・フォアボレーと判別不能例、日英の適用版付き規則、硬式の技術資料に担当を絞ることを推奨します。** 拡張の可否と費用上限を親に判断いただきたいです。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}