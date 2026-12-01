[PR #2828](https://github.com/Motoki0705/tennis-lab/pull/2828) をレビュー可能な状態で作成しました。ブランチは `codex/parent-2741-issue-2741-eval`、HEADは `48a841dbdc570152eb17e5dcfb2d46a1c9e30205` です。CIは起動済みです。

- 全4view・4fold LOCOと、2D指標、候補recall、イベント窓別採点、clip単位のpaired bootstrapを実装しました。各foldで除外カメラの球データを差し替え、対応するfoldの入力と3D出力が一致することを確認しました。
- 外部球反映の55clipは人物由来のalignmentを再利用していましたが、その再利用には#2241の球由来の共有向きとの一致が必要でした。残る14clipはその共有向きから直接幾何を作っていました。今回、保存コートと選手の足元観測から共通幾何を再構成し、**69/69clip（train 47・val 11・test 11）が幾何の受入条件を通過**しました。移動の可能性がある4clipと、単clipの向きが確定しなかったclip_012は警告を記録しました。 [幾何manifest](https://github.com/Motoki0705/tennis-lab/blob/48a841dbdc570152eb17e5dcfb2d46a1c9e30205/outputs/loco-geometry/inventory-main/result.json)
- pytestは新規10件を含む60件が成功し、pre-commitも通過しました。実clip_027ではv4/v5のイベント列とcoverageが一致し、空の予測に対して外部2D参照の784点すべてをLOCO失敗に計上しました。

AI目視監査ラベルの入力形式と既存ruleによるイベント採点手順をREADMEに記載しました。実検出キャッシュを使う主要7条件の比較は後段です。 [評価README](https://github.com/Motoki0705/tennis-lab/blob/48a841dbdc570152eb17e5dcfb2d46a1c9e30205/src/tennis_scene/evaluation/ball3d/README.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}