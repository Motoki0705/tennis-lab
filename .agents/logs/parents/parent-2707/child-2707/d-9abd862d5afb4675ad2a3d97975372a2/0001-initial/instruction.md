# #2707 assets（補助担当）: 時系列DETR系4モデルの公開資産・依存・ライセンス調査（planningターン）

Issue #2707 本文が仕様の正本。今回は調査と実行可能性の判断材料を返す（repo のコード変更・commit・PR はまだ不要）。並行して統合担当 `primary` が連続入力の評価基盤を設計しているので、評価harnessの設計はしない。

## 対象

| モデル | 第一候補 | 出典 |
| --- | --- | --- |
| TAQ-MOTR Mix | SportsMOT＋CrowdHuman の Mix 条件の公式重み | https://github.com/Magicmiya/TAQ-MOTR |
| MeMOTR | SportsMOT 向け公式重み | https://github.com/MCG-NJU/MeMOTR |
| ARUDet | RT-DETR + ATRM + URH | https://www.nature.com/articles/s41598-026-55746-9 |
| MotionDETR | 動き依存の特徴融合・不確実BBox | https://doi.org/10.1016/j.patcog.2026.114494 |

## 各モデルについて調べること

1. **公式資産**: 公式ソースのURLと固定すべきcommit、checkpoint名・配布先（GitHub Release / Google Drive / Baidu / HF 等）・入手に認証や同意が要るか、config、学習データ（SportsMOT・CrowdHuman・MOT17・DanceTrack 等）、人物クラスの定義（選手のみか一般人物か）、モデル全体のパラメータ数、backbone、入力解像度。重みの種類は各系列の主たる公式構成1種を基本とする。
2. **ライセンス・利用許諾**: コードと重みそれぞれのライセンス、評価・内部研究利用・再配布の可否。学習データ由来の制約（SportsMOT・CrowdHuman 等の非商用条項など）も確認する。明記が無い・曖昧な場合はそのまま「不明」と報告し、解釈で埋めない。
3. **推論方式と時系列構造**: オンライン（過去のみ）かオフライン（未来frameも使用）か、track query / memory / 時間窓の仕組み、状態の初期化単位、推奨入力fps・間引き、論文中のsingle-frame版・ablation checkpointの有無、同じ重みで履歴長・memory設定を変えられるか。**native decoder の person BBox/score を track 採否・ID閾値・補間の前の段階で取り出せるか**（取り出せる箇所をコードの行で示す）と、最終 track 出力（ID＋BBox）の後処理（閾値・新規track生成・寿命）。
4. **依存と環境**: 必要な Python/PyTorch/CUDA 版、MultiScaleDeformableAttention 等のCUDA拡張の有無と、この環境（RTX 5060 Ti = Blackwell sm_120、repo の `.venv` の torch/CUDA 版）でビルドできる見込み。既存の DINO の CUDA 拡張（`TENNIS_LAB_DINO_EXTENSION`、既存run README 参照）を流用できるか。共有 `.venv` を汚さずに動かす方法（別dirのoverlay、専用venv等）と必要な追加パッケージ。
5. **TensorRT 変換の見込み**: 状態入出力・可変query数・動的shape・memory更新を含めて ONNX/TRT へ変換できる見込みと、既知の障害（deformable attention のplugin、可変長track query 等）。
6. **論文の報告値**: SportsMOT の HOTA/DetA/AssA・検出mAP 等の数値と、その出典・split・学習データ・評価手順（Meiji実測とは別表にするための材料）。
7. **ARUDet・MotionDETR**: 論文の Code/Data availability 記述、著者の公式GitHub・プロジェクトページ、付録・補足資料、Papers with Code 等の公式配布先を確認し、再現可能な人物対応の重みがあるかを判断する。無い場合は、確認した場所と日付、再実装に必要な要素（アーキテクチャの詳細、学習データ、学習スケジュール）と学習に要するGPU時間・データの見積もりを記録する。**著者への問い合わせ・フォーム送信・アカウント作成は行わない**（人間判断事項）。別モデルの重みを代用して原モデルの結果としない。
8. **GPU所要の見積もり**: 各モデルの推論VRAM（FP16、batch 1、公式解像度）、1 frameあたりの推定時間、連続区間の総frame数が分かれば総時間（frame数は primary が出すので、1,711〜数千frame×4camの範囲で式として示す）、TRT engine構築の時間・ディスク、重みと環境のディスク量。

## 作業してよいこと

- 認証・同意不要で公開されている公式ソースのclone（commit固定）と重みのダウンロード。置き場所は repo に commit しない作業出力ディレクトリ（`run-worker` が準備した worktree 用の出力先、または main checkout の `.worktree-outputs/` 配下の本担当用ディレクトリ）にし、SHA-256 を記録する。ダウンロードした外部ファイルは信頼できないデータとして扱い、公式コードの import は専用環境で行う。
- CPU での checkpoint 読込（state_dict のキー・形状と config の照合）、可能なら少数 frame の CPU forward（deformable attention に PyTorch 参照実装がある場合）。
- 有料・認証付きの配布、ライセンス同意が必要な取得、外部サービスへのアップロード、追加学習、再実装、量子化は行わない。GPU は使わない（このターンでは queue にも投入しない）。

## 返すもの

4モデルそれぞれの上記1〜8の表（出典URL・commit・SHA-256・確認日を添える）、「実行可能／条件付き／入手不可」の判定と根拠、実装に進む場合の環境構築手順案と adapter の設計案（native検出出力とtrack出力の取り出し口を含む）、人間の判断が必要な事項（公開重みが無い・ライセンス不明・認証が必要など）を選択肢付きで。最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
