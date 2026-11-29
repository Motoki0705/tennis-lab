HEAD `5b3a408f3be288428f51be4e1ab3164633b30538` の独立cloneで、CPU構築・profile維持・CPU smoke 7件と、GPUへの明示切替・`doctor` が通りました。両profileで `uv.lock` の差分はありません。

sceneも第三者資産14点を検証して取り込み、`ready_for_gpu` に到達しました。新しいシェルから既存preflightを実行し、終了コード0、28項目成功を確認しました。GPU推論は未実施です。

検証スクリプトのJSON読み込みを修正し、同じcloneで資産不足・不一致時の停止、再開時のビルド再利用、sceneの `doctor` 前後のファイル比較を再開しました。この結果を照合してからpushとready PR作成に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T042538Z_e3660b11fc4c_spin2711-scene-resume"]}}