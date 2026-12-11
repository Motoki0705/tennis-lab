[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328) を ready で更新しました。標準の人物検出と2D姿勢を RF-DETR-L・RTMPose-X に切り替え、`match_pipeline` は両モデルに CUDA autocast FP16 を指定します。DINO・ViTPose-H の明示選択と既存成果物の読み込みは引き続き利用できます。両モデルの重みは所定の位置に配置し、SHA-256 の一致を確認しました。

- **GPU実行** `clip_027` の標準再構成が、登録済みの共通コート校正を使って 445.96 秒で完了しました。4カメラ・235フレームの `scene.npz` を読み戻して確認しました。初回はクリップ単体のコート校正で `cam0` の inlier が基準の8件に対して7件で停止し、再実行では `cam3` に `drift_unobservable` の警告が出ました。[成果物の照合記録](https://github.com/Motoki0705/tennis-lab/blob/3e7e5843aa4c6987bd2ac78e9419887875d6c077/outputs/i3476-clip027-shared-court/verification.json)
- **ローカル検証** GPU実行版 `ed859de9c` で関連テスト226件、実行記録を追加した最終HEADで push 前の規約テスト273件が合格しました。規約テストの所要は255.85秒でした。広範囲のテストで残った15件の失敗は変更前のベースラインでも再現しました。

後段の品質は未評価であることを関連文書と knowledge に記録しました。TensorRT FP16 エンジン、先読み・非同期転送、固定7本の速度・品質比較は後続作業です。マージ後は、親からの続行指示を受けて統合版の既定値と重みの配置を照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4328,"head":"3e7e5843aa4c6987bd2ac78e9419887875d6c077","verification":[{"status":"passed","summary":"両モデルの重みの配置とSHA-256の一致を確認"},{"status":"passed","summary":"GPU実行版ed859de9cで関連テスト226件に合格"},{"status":"passed","summary":"最終HEADのpush前規約テスト273件に合格し255.85秒で終了"},{"status":"passed","summary":"ed859de9cの新既定でclip_027の標準再構成を445.96秒で完了し4カメラ235フレームのscene.npzを照合"}]}