E015 の validation 11 clip の固定入力を SHA-256 で照合しました。評価用の detached worktree と候補 worktree はともに clean です。候補 `dded860a3caec44aceab5609a3c1347e408f3de3` の診断付き再生は 297.18 秒、終了値 0 でした。通常再生・採点・pytest のジョブは実行中です。

コード確認では、局所 fit の無効時と棄却時の挙動を確認しました。有効時は汎用トレースの一部に置換前の回転が残ります。固定の採点 CLI は組立後の mesh の回転を使います。[E015.md](https://github.com/Motoki0705/tennis-lab/blob/dded860a3caec44aceab5609a3c1347e408f3de3/outputs/e015/E015.md)

完了通知を受けて、採点値と NPZ の照合、置換行・回収行の集計、4カメラの映像判定を続けます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T083121Z_6983caef348f_e015-independent-validation","20261203T083403Z_f45683be1b5d_e015-capture-placement"]}}