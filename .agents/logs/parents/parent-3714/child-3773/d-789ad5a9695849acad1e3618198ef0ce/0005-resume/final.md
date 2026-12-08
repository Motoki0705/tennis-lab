明治 V6 の再取り込みが完了し、reviewed_sequence と Auto の独立参照の SHA-256 が固定値と一致しました。reviewed_sequence の得点系列では、排他的な開始候補が複数あるクリップは0件でした。

実装 HEAD `f903242d817412da5c357cc46b157a5869f05814` と main を、同じ DB 入力で比較するジョブを起動しました。結果を受けて、保留の由来率、厳格統計・方針・QA の一致、監査と場面の再出力を確定し、記録 PR #3829 を更新します。[実装 PR #3828](https://github.com/Motoki0705/tennis-lab/pull/3828) · [記録 PR #3829](https://github.com/Motoki0705/tennis-lab/pull/3829)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T214629Z_7024aca06f49_meiji-v6-3773-current-comparison"]},"pr":3828,"head":"f903242d817412da5c357cc46b157a5869f05814","verification":[{"status":"passed","summary":"現行HEADで明治V6を再取り込みし、両構成の参照ハッシュが固定値に一致"},{"status":"passed","summary":"現行HEADで回帰989件、PostgreSQL・Docker対象4件、規約296件、Ruff・mypyに合格"}]}