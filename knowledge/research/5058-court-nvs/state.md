# テニスコートの単画像からの新視点生成

[研究課題 #5058](https://github.com/Motoki0705/tennis-lab/issues/5058) の合意 v1 を適用する。E001 は Issue の E01（SEVA v1.1）、E002 は E02（ViewNeXt）に対応する。実験結果は[実験一覧](ledger.md)、判断する問いは[仮説一覧](hypotheses.md)に残す。

## 2026-12-26 の準備状況

- 基準は tennis-lab の `7b3d2e90bba667ee57115ea99f2afcebc4ea2806`。作業ブランチは `research/i5058-court-nvs`。両モデルとも未計測で、FT 対象は未選定。
- E001 は [SEVA](https://github.com/Stability-AI/stable-virtual-camera/tree/fe19948e9b7bea261ab2db780a59656131404a83) と [modelv1.1.safetensors](https://huggingface.co/stabilityai/stable-virtual-camera/tree/e538e251c1009e9a41cf8b7fee5f21332a1960de) を対象とする。公開メタデータでは 5,056,009,640 bytes。重みの取得可否を確認した段階で HTTP 403。アクセス許可の確認が必要。
- E002 は [ViewNeXt の image mode](https://github.com/phai-lab/ViewNext/tree/15568e71b1a188d24212b555874e6ac6c6a45182) と [通常版のアダプタ](https://huggingface.co/Journey9ni/ViewNeXt/tree/69d1526038127d394c117e144a4e578c9c10754f) を対象とする。[MiniMax-H3 の指定版](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) の公式手順が指定する transformer、VAE、テキストエンコーダ、processor の合計はメタデータ上で約143.4 GB。公式の短辺768 pxの目安はピーク約74 GiB。L4 で重みを変えずに処理できるか、テキスト埋め込みと生成を分離して調べる。
- 次に既知カメラの参照・目標ペアを固定し、目標カメラで規定コートを投影する。入力校正が推定となる実写真の観測は別に集計する。モデル出力を見て評価用の点や要求を選び直さない。
- Colab の接続確認時に稼働中の VM は0台。E001・E002 の累計 L4 確保時間は0時間、残り4時間。FT と強化学習は初回比較の実測を受けた予算合意後に扱う。

## 最終 test の事前登録

初回の比較では最終 test を開かない。
