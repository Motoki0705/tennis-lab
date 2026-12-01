# #2961 続きの指示（記録の PR を作る）

実装の PR #2997 は、main にマージされました（merge commit `76febf44e33300b00e360118100b84fbe26e7da9`）。記録の PR を作ります。

1. `git fetch origin` を実行し、`origin/main` を記録の branch（`codex/parent-2748-issue-2961-record`、HEAD `01739dee37c7b14f4d20e4dbb1615879448b3805`）に取り込みます。
2. 記録の中で実装の HEAD を参照している箇所を確かめます。
   - 再現の手順で実装の commit を指定している場合は、マージ済みの HEAD（`6135eb0d`）が main に入ったことと矛盾しないようにします。
   - knowledge の番号が、`origin/main` の `knowledge/nodes/tennis_scene/.sequence` と衝突しないことを確かめます。
3. 検証
   - `kg_repro_paths.py --strict`
   - `kg_validate.py --check-summary --base-ref origin/main`
   - 再現スクリプトは、main の実装で最後まで実行して確かめます（GPU を使わない範囲）。
4. 記録の PR を作ります。
   - `--base main`、ready、本文は日本語にします。
   - 本文に `Closes` は書きません（#2961 は閉じています）。`Refs #2961` とします。
   - 本文には、次を書きます。
     - 記録したノードの一覧
     - 試験区間の主要な数値
     - 段階 A2 の結論
     - レビューの M3（フレームの欠けの監査）と M5（留保区間を除いた再選定）
     - 検証の結果
   - ローカルの絶対パス・セッション ID・メールアドレスは書きません。
5. 記録の PR の CI の結果を待たずに報告して構いません。

## 最終報告
- 記録の PR の番号と HEAD
- 取り込んだ main の SHA
- 検証の結果
- CI の状態
