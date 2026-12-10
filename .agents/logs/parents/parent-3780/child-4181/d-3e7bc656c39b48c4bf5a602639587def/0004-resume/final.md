CODEx CLI で `gpt-6.1-terra` / `max` の応答を確認しました。正式名を反映した `d38c8d3bc` で回帰18件と pre-commit が合格しました。Terra の3クリップ実行は、実行開始を確認した Sol の後ろに共有GPUキューへ登録済みです。両モデルの実データ結果は未確認です。

#4182 向けに、注釈の完了を確認する進捗ファイル、ボール位置とイベント受領記録の場所、既存の比較コマンドで読む手順を記録しました。合成2クリップで比較コマンドが早期入力を読み込み、イベントフレームが確定版と一致しました。コート座標系の `winner_side` は向きの確定後に利用できます。 [#4181 の引き継ぎ](https://github.com/Motoki0705/tennis-lab/issues/4181#issuecomment-7574002563)

更新版の push 前規約テストを実行中です。結果と #4033 のブランチ更新を確認して、[ドラフト PR #4193](https://github.com/Motoki0705/tennis-lab/pull/4193) に反映します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T032910Z_2cf161a732fe_i4181-prepush-d38c8d3bc"]},"pr":4193,"head":"18b149d2b412e7090ade67c4e57f31accb8c39eb","verification":[{"status":"passed","summary":"手元のd38c8d3bcで回帰18件（42.43秒）とpre-commitに合格。実機Codex CLIがgpt-6.1-terra / maxで応答"},{"status":"passed","summary":"比較用の早期入力を合成2クリップで読み込み、イベントフレームの一致と未完了時の拒否を確認"},{"status":"not_run","summary":"gpt-6.2-solの実行開始を確認。gpt-6.1-terraは共有キューID 0-8203126774009691495_2026-12-10T03-27-05-990308504Z_333246_i4181-gpt-6-1-terra.job で登録済み。実データ結果は未確認"},{"status":"not_run","summary":"最新版d38c8d3bcのpush前規約テストは進行中。PR公開HEADは18b149d2b"}]}