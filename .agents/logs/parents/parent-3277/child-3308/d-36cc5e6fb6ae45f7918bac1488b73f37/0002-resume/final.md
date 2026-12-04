E011 の独立再現が完了しました。validation 11 clip で E008 の主・副指標、採否判定、clip 別の値が完全に一致し、`eligible=true` を再現しました。候補・基準・参照の NPZ は過去の対応出力と各11本すべて SHA-256 が一致しました。[E011 検証記録](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e011/E011.md)

- mesh 可用率は **99.66465% → 99.91204%**（差の95%区間 **+0.11549〜+0.43778 pp**）、消失区間は **46 → 13**（差の95%区間 **−53〜−14件**）。回収90行の集合は E008 と一致し、残り36,290行は基準とバイト一致しました。
- 回収行と前後の基準との向きの差は、比較可能な89行で90°以上が0件でした。弱い幾何参照との差は15/56行で90°以上で、対応する基準近傍の中央値も10/56行で90°以上でした。隣接 root 距離の最大は5.99 cmでした。[回収行と品質指標](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e011/validation.iick6Y/recovered-frames.csv)
- 評価コード・固定参照・本番既定値の差分はなく、追加経路に静かなフォールバックは見当たりませんでした。固定 CLI に新規4項目の既定値を明示した再生も、基準と11本すべて一致しました。関連 pytest は **184件通過**（30.64秒）です。

`codex/parent-3277-issue-3308-e011` の HEAD は `849cdea7e6d973dab28ce6278d59cf8aaeead43b` で、worktree は clean です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}