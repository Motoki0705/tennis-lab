# #2707 assets: TRT16 変換の準備（CPU でできる範囲）

adapter の実装と CPU 照合をありがとう。親の判断（判断ID `aa8495b8126e4078b60a5069fc4c1513`）を伝える。

## 親が決めたこと

- 時系列モジュールの感度条件を固定した。TAQ-MOTR Mix は `qpn_interact_max_state` = 1（標準）と -1。MeMOTR は `long_memory_lambda` = 0.01（標準）、0、0.04。どれも PT16・stride 1・全cohortで測る。推論時の感度比較と明記し、単フレーム版の代わりにはしない。`ASSETS.md` の該当箇所にこの固定値を反映する。
- 重みの利用条件は人間の回答待ちのまま。このターンも GPU と training queue は使わない。

## このターンですること（TRT16 の準備）

1. 各モデルの1フレーム分の学習済み演算（backbone・encoder・decoder・学習済みの状態更新）を、状態（track query・memory・mask など）を明示した入出力の ONNX として export する。固定 H/W（TAQ 768×1344、MeMOTR 800×1422）、batch 1。可変 track 数は、上限容量＋有効mask で表すか、動的軸の profile で表すかを比べて選び、理由を記録する。ID 管理・lifecycle・Hungarian などのホスト処理は ONNX の外に残す。
2. MSDA は ONNX GridSample による表現と、TensorRT の MSDA プラグイン（v2）を使う表現の両方を検討する。CPU で実行できるのは GridSample 版なので、そちらで parity を取る。プラグイン版は export できる形まで作り、検証は GPU 段階に回す。
3. ONNX Runtime CPU（FP32）と PT FP32 adapter を、Meiji の連続フレーム（例 `video_000/clip_003` cam0 の 0〜5、可能なら交差を含む区間も）で照合する。raw の BBox・score、track の BBox・score・ID、状態テンソルの shape・dtype・値、NaN、reset 後の再現を比べ、差の分布（最大・P95）を receipt（JSON）に残す。容量超過・空状態・reset 直後の挙動をテストで押さえる。
4. GPU 段階の計画: TRT FP16 engine の構築コマンド（trtexec または Python API）、必要なプラグイン、構築時間とディスクの見積もり、PT16 との parity 判定に使う既存の共通閾値（`src/utils/inference_parity.py`）の当てはめ方。PT16 smoke（6連続フレーム）と TRT16 smoke のコマンドを、training queue に投入できる形（`--resource half` か `all` かの判断と理由、`--provider codex --issue 2707`、絶対パス）で ASSETS.md か専用スクリプトに用意する。
5. 変換が成立しない部分（演算の非対応、動的形状の制約など）は、理由と回避案（ハイブリッド条件にするか、未実施にするか）を分けて報告する。暗黙の fallback や単フレーム化はしない。
6. テストと pre-commit（ruff・mypy）を通して `codex/parent-2707-issue-2707-assets` に commit・push する。PR は作らない。

## 返すもの

commit SHA（完全）、ONNX export の構成と選んだ理由、ONNX Runtime CPU parity の結果（差の分布）、TRT 構築計画とコマンド、GPU smoke のコマンドと見積もり、未解決点。最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
