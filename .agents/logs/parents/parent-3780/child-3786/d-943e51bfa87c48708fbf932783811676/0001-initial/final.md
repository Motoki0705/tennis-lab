#3786 の試合生成コマンドを実装し、`1636da4f7` にコミットしました。元動画と人の注釈から、再構成、Codexによるボール2D・イベント・終了原因の注釈、選手ID連結、manifest生成までを実行します。個別の球公開CLIと多視点シーンの公開・復元サブコマンドを削除しました。

pre-commit と局所テスト10件が通りました。合成映像で、中断後の段の再利用、設定・成果物の変更の拒否、目録と既存の分析読み込みを確認しました。新規試合の評価区分は全クリップを `test` で初期化します。[実装と検証の記録](https://github.com/Motoki0705/tennis-lab/issues/3786#issuecomment-7510607605)

コミット版の回帰テストとpush前検証は独立ジョブに登録済みです。`match_001` の2クリップでの形式・注釈比較は共有queueの開始待ちで、workerの復旧が必要です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T081345Z_bd69215f44ec_i3786-prepush","20261208T081345Z_c49e806064dd_i3786-final-regressions"]},"pr":null,"head":"1636da4f7b5e7886d1be78404d8fc0f1cc02befe","verification":[{"status":"passed","summary":"コミット時のpre-commitでRuffとmypyに合格"},{"status":"passed","summary":"局所テスト10件に合格。合成映像で中断・再開、変更の拒否と分析読み込みを確認"},{"status":"not_run","summary":"実データ2クリップの形式と注釈の比較は共有queueのworker復旧待ち"}]}