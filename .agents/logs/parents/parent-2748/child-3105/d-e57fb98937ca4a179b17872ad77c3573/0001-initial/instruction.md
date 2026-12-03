# #3105 調査指示（C13: 誤差伝播の研究の介入経路と、事前登録の下書き）

子 Issue #3105 の本文（`gh issue view 3105`）の目的・範囲・受入条件を満たします。

## 背景
- #2748 は Phase 3 に入りました。誤差伝播の研究は、multiview-v6（#2882）の公開後に始めます。V5 での先行実験はしません。
- このタスクは、その準備です。現行のコードで実際に成立する伝播経路を確かめ、事前登録の下書きを作ります。
- 研究の内容は、#2748 本文の「Phase 3 追加研究：RGB映像から統計までの誤差伝播・情報損失・必要精度」の節が正本です。最初に全体を読んでください。

## 起点
- C5 の比較: `src/tennis_scene/analytics/comparison/`、PR #2998・#3008。
- C7 の coverage 評価: `src/tennis_scene/evaluation/ball3d/coverage.py`、knowledge の `run-i2992-auto-ball-coverage`。
- C9・C10 の段階別の欠落: knowledge の各 run（#3021・#3029）。
- C11 の劣化 API: `src/tennis_scene/evaluation/ball3d/degradation.py`、knowledge の `run-i3033-auto-ball-degradation`。
- 状態機械とスコア: `src/tennis_scene/analytics/point_outcome/`。

## やること
1. 本文の B1〜B5・E1〜E5 と「伝播の切り分け」1〜6 について、現行のコードの介入点・再計算の範囲・接続できない経路とその理由・必要なアダプターを表にします。参照したコードの位置（ファイルと関数）を書きます。
2. 各切り分けの実験設計を書きます。固定するもの、再計算するもの、oracle 固定条件、seed、入力ハッシュの記録方法を含めます。
3. 中間段階と最終段階の指標を一覧にします。統計ごとの許容誤差・必要な coverage・誤確定率の上限は、人間の確認事項として並べ、数値は空欄にします。
4. V6 の69クリップを前提に、条件の数と CPU・GPU の費用を、既存の実行記録から見積もります。
5. 下書きは記録用の branch `codex/parent-2748-issue-3105-record` の `knowledge/runs/run-i3105-error-propagation-prereg/preregistration-draft.md` に置き、commit・push します。knowledge のノードはまだ作りません。PR も作りません。

## 規則
- V6・V5 のデータでの測定・実行はしません。コードは変えません。GPU は使いません。
- 許容値を決めません。数値の候補を書く場合は、本文の候補強度の例のように「未確定」と明記します。
- 本文が求める区別（無劣化の参照との差と、独立 GT への絶対誤差。V6 が独立 GT でない項目）を設計に入れます。
- 共有 `.venv` で `uv sync` を実行しません。
- 公開する文書に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 受入条件ごとの状態
- 経路表の要約（接続できない経路と、必要なアダプター）
- 人間の確認事項の一覧
- 条件の数と費用の見積もり
- 記録用の branch の HEAD
