Co-DINO Swin-L／ViT-Lの公式重みを固定し、推論adapterと事前検証をreadyで公開しました。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

ブランチ `codex/parent-2702-issue-2702-primary`  
HEAD `ae48fe9dfa2e0c389c07999490e36a260cee0313`

- 両モデルのCPU出力は公式 `simple_test` と完全一致し、B=1のONNX exportはグラフ検査とSHA-256照合に合格しました。
- PT16の4枚smokeで、NVML最大サンプルはSwin-Lが4.95 GiB、ViT-Lが10.44 GiBでした。6,844枚の推論見積もりは約72分と156分で、動画デコード・採点・保存の時間が加わります。
- CPU FP32とCUDA PT16の1画像診断では、全スコアで両モデルが共通parity基準を下回りました。TensorRTの実機build・parityと固定セット全件の計測は未実施です。 [実行記録と再現コマンド](https://github.com/Motoki0705/tennis-lab/blob/ae48fe9dfa2e0c389c07999490e36a260cee0313/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

関連テスト51件、ruff、mypy、最終HEADの規約テスト121件が通りました。規約テストの所要は76.85秒です。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46709874598)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}