E006 の基準診断と S1〜S6 の CPU 再生・採点をローカルジョブに投入しました。S1 が validation clip の再生に入ったことを確認しました。

固定評価コミットは `9bdf7f649946b5942475cb6eb52db7cb39ac7c28` です。E002 の参照・基準は両 receipt と全22 NPZ の SHA-256 を照合しました。強い参照マスクの28,921行のうち、基準で採点できる行は28,906行です。診断の試行では1 clip の1,088行で固定スコアと一致し、既存テスト24件も通過しました。

初回の感度ジョブは、起動記録の書き込みが空ディレクトリの検査と競合し、再生前に終了しました。起動記録の保存先を修正して再投入しました。

- [基準診断の出力先](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e006/diagnosis.Qf1mk0)
- [感度評価の出力先](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e006/validation.Sg7CEV)

両ジョブの終了後に、条件別の95%区間・採否、回収フレームの品質、向きの改善案を集計して E006 の記録にまとめます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T035116Z_83bc506da279_e006-validation","20261203T035133Z_bd945821e2aa_e006-diagnosis"]}}