E012 を完了しました。validation 11 clip で反転疑いは **29区間・89行**。強い参照との差が135°以上だった22行すべてと、弱い参照との差が90°以上だった61行中58行を含みます。E008 の回収90行のうち、2行が疑い区間内の欠測フレームにありました。

4視点の映像では、clip_002 P1 f422–434 と clip_023 P4 f1568–1573 で mesh が選手と逆を向いていると見られました。一方、clip_012 P4 f225・f234 では mesh が映像と整合し、強い参照の方位が約180°跳びました。E010 で悪化した clip_012 P3 f784 の基準の前後差は **2.18°** で、反転疑い区間の外でした。

基準の fit とゲートを固定した180°反転の仮計算では、135°以上が **22→0行**、heading P95 の clip 平均が **17.00394→16.99031°** でした。CPUジョブは終了コード0で、一覧31枚・個別372枚のフレーム対応を検証しました。[実験記録](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e012/E012.md) · [映像索引](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e012/visual/README.md) · [子Issueの証拠](https://github.com/Motoki0705/tennis-lab/issues/3308#issuecomment-7369224559)

ブランチ `codex/parent-3277-issue-3308-e012`、HEAD `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`。Git差分はありません。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}