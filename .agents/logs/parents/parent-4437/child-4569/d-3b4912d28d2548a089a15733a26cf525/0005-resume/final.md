[PR #4630](https://github.com/Motoki0705/tennis-lab/pull/4630) に短い学習の結果を追記しました。

- DPT T32、ConvNeXt T8 は各8更新と評価1回を完走。所要時間は130.48秒、61.18秒でした。
- 両経路のcheckpointと実験記録で、dataset・clip・splitのdigest、設定、seed、Git commitの一致を確認しました。
- 同値検査は1,300件・1,800件とも差分0、全体CIはmainにない失敗0件です。
- 学習は動作確認の規模で、評価精度は低く、比較基準は更新していません。

実験記録を追加したローカルコミット `51447215943aa39a195a81aff167717fa64069b3` の規約テストを開始しました。合格後にpushし、PRの検証記録を更新します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T234019Z_f717454f08bf_i4569-prepush-514472159"]},"pr":4630,"head":"c60a417fbce9f47a25467c7021d5fb122b34c767","verification":[{"status":"passed","summary":"実装HEADで1,300・1,800 clipの新旧同値検査は差分0。4camは47/11/11同期clipを確認"},{"status":"passed","summary":"DPTとConvNeXtの実データ学習を各8更新・評価1回完走。checkpointと実験記録の照合に合格"},{"status":"passed","summary":"関連テスト1,167件合格、5件skip。実装HEADの規約テスト373件合格。全体CIはmain固有を除く新規失敗0件"},{"status":"passed","summary":"記録追加コミット514472159のknowledge検証は972ノード、エラー・警告0件。再現スクリプトの参照4件も確認"},{"status":"not_run","summary":"記録追加コミットのpush前規約テストは独立jobで実行中。成功後にpush予定"}]}