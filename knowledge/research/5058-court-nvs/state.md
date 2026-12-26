# テニスコートの単画像からの新視点生成

[研究課題 #5058](https://github.com/Motoki0705/tennis-lab/issues/5058) の合意 v2 を適用する。E001 は Issue の E01（SEVA v1.1）、E002 は E02（ViewNeXt）に対応する。実験結果は[実験一覧](ledger.md)、判断する問いは[仮説一覧](hypotheses.md)に残す。

## 2026-12-26 の準備状況

- 基準は tennis-lab の `7b3d2e90bba667ee57115ea99f2afcebc4ea2806`。[統合 PR #5059](https://github.com/Motoki0705/tennis-lab/pull/5059) は `research/i5058-court-nvs`。E001 の2枠条件は8枚生成し、確認用の採用は0/4。E002 は未計測で FT 対象は未選定。
- E001 は [SEVA](https://github.com/Stability-AI/stable-virtual-camera/tree/fe19948e9b7bea261ab2db780a59656131404a83) と [modelv1.1.safetensors](https://huggingface.co/stabilityai/stable-virtual-camera/tree/e538e251c1009e9a41cf8b7fee5f21332a1960de) を対象とする。公開メタデータでは 5,056,009,640 bytes。アクセス許可後に重みの取得と照合を完了。VAE と CLIP の重みの照合とオフラインでのインスタンス化に成功した。
- E002 は [ViewNeXt の image mode](https://github.com/phai-lab/ViewNext/tree/15568e71b1a188d24212b555874e6ac6c6a45182) と [通常版のアダプタ](https://huggingface.co/Journey9ni/ViewNeXt/tree/69d1526038127d394c117e144a4e578c9c10754f) を対象とする。[MiniMax-H3 の指定版](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) の公式手順が指定する transformer、VAE、テキストエンコーダ、processor の合計はメタデータ上で約143.4 GB。公式の短辺768 pxの目安はピーク約74 GiB。T4 で重みを変えずに処理できるか、テキスト埋め込みと生成を分離して調べる。重みの利用前に[MiniMax-H3 の利用地域](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)と割り当て先を照合する。
- 既知カメラの参照・目標ペアと再投影を[事前検査](preflight.md)で固定した。入力校正が推定となる実写真の観測は別に集計する。モデル出力を見て評価用の点や要求を選び直さない。
- 初回は L4 未割当、2回目は初期接続に失敗して解放済み。L4 の空き待ちを中止し、利用者の指定で以降は Colab T4 を使用する。[E001](experiments/E001.md) の a03 は全8枚を回収して解放済み。a04 は上流コードの取得時に停止し、解放済み。次は `i5058-t4-seva-05`、ジョブ `e001-a05` で同じ21枠条件を検証する。L4 約70秒、T4 約412秒・約886秒・約84秒で計26分を計上し、累計4時間の残りは3時間34分以内。FT と強化学習は初回比較の実測を受けた予算合意後に扱う。

## 最終 test の事前登録

初回の比較では最終 test を開かない。
