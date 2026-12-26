# テニスコートの単画像からの新視点生成

[研究課題 #5058](https://github.com/Motoki0705/tennis-lab/issues/5058) の合意 v3 を適用する。E001 は Issue の E01（SEVA v1.1）、E002 は E02（ViewNeXt）に対応する。実験結果は[実験一覧](ledger.md)、判断する問いは[仮説一覧](hypotheses.md)に残す。

## 2026-12-26 の準備状況

- 基準は tennis-lab の `7b3d2e90bba667ee57115ea99f2afcebc4ea2806`。[統合 PR #5059](https://github.com/Motoki0705/tennis-lab/pull/5059) は `research/i5058-court-nvs`。E001 の21枠条件で飽和画素率は大幅に低下。確認用の採用は2枠、21枠とも0/4。FT への移行は未決定。
- E001 は [SEVA](https://github.com/Stability-AI/stable-virtual-camera/tree/fe19948e9b7bea261ab2db780a59656131404a83) と [modelv1.1.safetensors](https://huggingface.co/stabilityai/stable-virtual-camera/tree/e538e251c1009e9a41cf8b7fee5f21332a1960de) を対象とする。公開メタデータでは 5,056,009,640 bytes。アクセス許可後に重みの取得と照合を完了。VAE と CLIP の重みの照合とオフラインでのインスタンス化に成功した。
- 合意 v3 で ViewNeXt を学習候補から外した。[NOTICE](https://github.com/phai-lab/ViewNext/blob/15568e71b1a188d24212b555874e6ac6c6a45182/NOTICE) と [MiniMax-H3 ライセンス第 V 条第3項](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) に基づく判断。E002 はカメラの光線照合のみ。生成や精度比較は実施しない。
- 既知カメラの参照・目標ペアと再投影を[事前検査](preflight.md)で固定した。入力校正が推定となる実写真の観測は別に集計する。モデル出力を見て評価用の点や要求を選び直さない。
- [E001](experiments/E001.md) a05 を含め、これまでの VM はすべて解放済み。Colab のセッション記録で L4 約70秒と T4 約412秒、886秒、84秒、7,032秒。準備・解放込みで累計約141分24秒、端数と余裕を含め144分を計上。上限4時間の残りは96分以内、T4 同時1台。作業全体のトークン消費は未集計。
- 次は `i5058-t4-seva-06` のジョブ `e001-a06`。小角度4組で並進の補正を検証する。確保から78分を停止目安とし、残りは保存・解放の余裕とする。FT・強化学習には実測後の予算合意が必要。

## 最終 test の事前登録

初回の比較では最終 test を開かない。
