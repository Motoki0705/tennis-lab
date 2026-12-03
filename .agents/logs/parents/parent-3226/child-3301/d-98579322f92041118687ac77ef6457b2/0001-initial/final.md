#3301の実装をコミットしました。DINOとViTPoseの前処理を先読みし、ViTPoseは次のバッチをGPUへ投入してから前のheatmapをデコードします。横断バッチの先読みは各ソース1件、heatmapの保持は最大2バッチです。

- ブランチ `codex/parent-3226-issue-3301-primary`
- HEAD `fa62a65feffb485363661a06a367086d7e2fd464`
- 関連pytestは133件成功（追加6件、41.62秒）。pre-commitのRuffとmypyも通過しました。

`clip_037` の変更前後比較は共有GPUで実行中です。初回はインポート設定の不足で推論開始前に終了し、設定を修正して再投入しました。同値性とモデル別計測は結果待ちです。結果の確認とpush前の規約テストを経て、ready PRにまとめます。 [#3301の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203742718725648151_2026-12-03T00-21-21-274351848Z_3820162_i3301-clip037-prefetch-parity-v2.job"]}}