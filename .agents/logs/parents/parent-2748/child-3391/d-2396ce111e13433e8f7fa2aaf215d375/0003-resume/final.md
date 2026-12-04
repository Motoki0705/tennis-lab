開発85条件すべての保存ハッシュと判定を照合しました。train・val 合算では、26水準中17水準が3 seed すべてで事前基準を満たしました。サーブ試行欠落で残存サーブを点の開始として誤確定した例と、強い勝者反転で8〜15件の誤確定が出た結果も記録しました。 [開発集計](https://github.com/Motoki0705/tennis-lab/tree/1c02e98b15bf02ebdb4d49bc37b54430264aaa74/knowledge/runs/run-i3391-match-sequence-robustness)

開発バッチは壁時計2,549秒・CPU 2,491秒。1条件の最大は48.87秒・RSS 1.51 GiBで、承認予算内です。

事前登録、実行コード、85条件の入力ハッシュを担当 branch の `1c02e98b15bf02ebdb4d49bc37b54430264aaa74` に固定しました。push 前の規約テストを起動済みです。成功確認後にこのコミットを push し、test を1バッチで採点します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T132745Z_ce9941afd4f6_i3391-freeze-prepush"]}}