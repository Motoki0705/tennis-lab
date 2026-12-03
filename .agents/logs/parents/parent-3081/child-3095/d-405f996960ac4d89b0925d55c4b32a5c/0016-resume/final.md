[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) の HEAD `8b52056056409a428b8f233ec6a5cd8afc20292a` で、meiji-ia の LSF `3461` と WSL の GPU ジョブが完走しました。両環境で commit・設定・入力が一致し、対象テスト76件、push 前の規約テスト279件、pre-commit、CI が成功しました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46917340567)

- **入力と実行**では、Drive の動画等5点、標準資産16点、共有校正10点を照合し、両環境で資産 preflight 27件が通りました。meiji-ia の入力取得は順に106.681秒、107.427秒、54.207秒。推論は652秒、Drive コピーは27秒、最終照合はさらに3秒でした。WSL の推論は740秒です。
- **保存と回収**では、Drive の終端記録が `completed / exit_code=0` でした。運用記録6点と SceneResult・診断9点を回収し、`load_scene_result` で v3・292フレーム・4トラックを確認しました。可視化を `outputs/tennis_scene/visualize/meiji-ia-e2e-clip-037/20261202T154210Z-1c74/clip_037.mp4` に保存し、代表フレームで4選手・ボール・コートを目視確認しました。
- **環境間比較**では、4トラックの ID と有効マスク7種類が完全一致しました。ボール軌道は P95 0.237 mm、最大0.658 mmで許容内です。3D関節は P95 0.807 mm、最大567.745 mmで、19,720点中12点が最大50 mmの比較基準を超えました。現状の設定では3D関節を両環境で同等扱いしません。
- **差の切り分け**では、カメラ校正が完全一致し、保存済み2D観測から12点すべての差を CPU で再現できました。最大差はトラック2・フレーム140の左足首で、cam3 の2D座標だけを差し替えると WSL の3D位置を2.16 mm以内に再現できました。2D推論内部で座標が分かれた要因は未特定です。

6件の運用記録を保全し、サーバーの専用 `runs/`・`data/` とジョブ専用一時領域の撤去を確認しました。bootstrap のビルドログは退避し、環境とともに保存しました。Drive の成果物パス、比較 JSON、検証結果を Issue と PR に記録済みです。[#3095 の受入証拠](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7351682774)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}