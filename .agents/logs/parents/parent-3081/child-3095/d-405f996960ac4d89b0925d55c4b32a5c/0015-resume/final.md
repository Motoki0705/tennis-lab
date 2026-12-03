[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) の HEAD `8b52056056409a428b8f233ec6a5cd8afc20292a` で、meiji-ia の LSF `3461` と WSL の GPU ジョブが完走しました。両環境で commit・設定・入力が一致し、元動画・標準資産・共有校正の計31点を照合しました。資産 preflight は両方とも27件成功です。

- meiji-ia の入力取得は動画等106.681秒、標準資産107.427秒、共有校正54.207秒。推論652秒、Drive コピー27秒、コピー後の最終照合3秒でした。WSL の推論は740秒です。
- Drive から SceneResult と診断を回収し、`load_scene_result` で v3・292フレーム・4トラックを確認しました。可視化は `outputs/tennis_scene/visualize/meiji-ia-e2e-clip-037/20261202T154210Z-1c74/clip_037.mp4` に保存し、代表フレームで4選手・ボール・コートを確認しました。
- トラック ID と有効マスク7種類は完全一致しました。ボール軌道の差は P95 0.237 mm、最大0.658 mmで許容内です。3D関節は P95 0.807 mm、最大567.745 mmで、19,720点中12点が最大50 mmの基準を超えました。現状の設定では3D関節を両環境で同等扱いしません。
- カメラ校正は完全一致しました。最大差はトラック2・フレーム140の左足首で、cam3 の2D座標だけを置き換えると WSL の3D位置を2.16 mm以内に再現できました。2D推論内部で座標が分かれた要因は未特定です。[実測と切り分けの記録](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7351682774)

結果を Issue と PR 本文に記録しました。片付けの初回は bootstrap ログを検出して停止したため、ログを退避する手順で再実行しました。完了した run の worktree は撤去済みで、残る専用領域の片付けを確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T161435Z_a115126db368_e2e-3095-meiji-cleanup-preserve-bootstrap"]}}