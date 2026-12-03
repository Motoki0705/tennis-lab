E015 で G90F45 を validation 11 clip で独立再現しました。E014 の全指標・採否判定・clip 別値が一致し、候補・無効対照・基準・参照の NPZ はそれぞれ照合先と11本すべてで SHA-256 が一致しました。関連 pytest は191件通過しました。[E015.md](https://github.com/Motoki0705/tennis-lab/blob/dded860a3caec44aceab5609a3c1347e408f3de3/outputs/e015/E015.md)

- 基準比で mesh 可用率は99.66465% → 99.91204%、消失は46 → 13区間。強い参照の向き指標は同値で、採否は `eligible=true` でした。
- E008 から変わった65行は E014 と同じ集合でした。残る36,315行は全配列でバイト一致し、E008 の回収90行はすべて有効でした。
- 弱い参照で方位を比較できた3,454行では、90°以上が76 → 53行、135°以上が24 → 13行に減りました。両方で mesh が有効だった3,458行のうち、4行は物理 heading が欠けていました。
- 4カメラの目視では、最大差の時点で4区間が候補の向きと整合し、1区間は判別不能でした。確認した時点で E008 からの悪化を認めた区間は0/5でした。[映像所見](https://github.com/Motoki0705/tennis-lab/blob/dded860a3caec44aceab5609a3c1347e408f3de3/outputs/e015/audit.Q6wKq5/visual/review.md)

コード確認では、refit 有効時に汎用 `StageRecorder` の最終回転と時間微分が置換前の回転を参照する点を記録しました。固定の採点 CLI は組立後の mesh の回転を使います。

実行 branch は `codex/parent-3277-issue-3308-e015`、HEAD は `dded860a3caec44aceab5609a3c1347e408f3de3` です。worktree は clean で、検証証拠を子 issue に保存しました。[#3308 の検証証拠](https://github.com/Motoki0705/tennis-lab/issues/3308#issuecomment-7373105081)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}