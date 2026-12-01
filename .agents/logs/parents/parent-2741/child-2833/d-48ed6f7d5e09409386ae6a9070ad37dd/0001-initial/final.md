#2833 のval設定探索を起動しました。11クリップ・44カメラで固定入力を照合し、現行Cの採否・座標・confidenceが保存済みv4と一致しました。

valの1クリップで7条件の全4視点・4fold LOCO、外部2D参照とAI目視ラベルでの4・10・20 px採点、73フレームの比較動画を確認しました。pytestは26件成功しました。試走の採点はファイル記述子上限で一度中断し、上限を引き上げて同じ保存予測から完走しました。

branch `codex/parent-2741-issue-2833-primary` のHEADは `ea94cad754b8bc378083063b3c356738b3dd4bd4` です。W・G各3設定の探索結果を受け取ったら、Kペアの共通設定と選択規則をコミットし、固定testを一括起動します。testと記録PRはその後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T080247Z_c870827485b2_meiji-val-search"]}}