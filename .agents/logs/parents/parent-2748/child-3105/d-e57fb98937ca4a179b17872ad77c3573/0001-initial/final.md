#3105 の事前登録案を `codex/parent-2748-issue-3105-record` に push し、リモートの HEAD `39745caf77da5e6307b5a8db482d3c60c51cda54` を照合しました。 [事前登録案](https://github.com/Motoki0705/tennis-lab/blob/39745caf77da5e6307b5a8db482d3c60c51cda54/knowledge/runs/run-i3105-error-propagation-prereg/preregistration-draft.md)

1. **介入経路** B1〜B5・E1〜E5の介入点、再計算範囲、未接続の理由をコード参照付きで表にしました。2Dからは固定校正で再三角測量し、派生3Dのマスクと来歴を下流へ渡す必要があります。3クラスのモデルstreamは接触統計と幾何まで接続でき、ポイント・スコアへの接続には、当該条件の観測からサーブ候補や欠測の根拠を作るアダプターが必要です。
2. **実験設計** 切り分け1〜6について、固定入力、再計算、oracle条件、seed、入力ハッシュを記載しました。無劣化V6との差と、独立確認GTへの絶対誤差は別々に報告する設計です。
3. **人間の確認事項** 32指標と幾何・帰属の追加指標について、許容誤差・必要coverage・誤確定率上限を空欄にしました。V6の予備評価後に、各指標の評価対象、参照、最小支持数、許容する上下限幅も合意します。
4. **費用** 69クリップで延べ247条件を未確定の計画案とし、既存記録からCPU工程を約2.1〜2.5時間と見積もりました。保存済み観測・予測を使う場合の追加GPUは0時間です。条件別のDB取込やアダプター開発の費用は含みません。

文書の参照・空欄・見積もりの算術、knowledge検査、合成fixtureの単体テスト39件、push前の規約テスト1件を確認しました。V5・V6での測定とGPU実行は0件です。PRとknowledgeノードは未作成です。同じHEADでKnowledge library CIを起動し、結果は未確認です。 [子Issueの証拠](https://github.com/Motoki0705/tennis-lab/issues/3105#issuecomment-7306497511) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46614901926)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}