E003 の原因を特定しました。**E4 ±1・seed 42 では、train の接触候補 410 件のうち 227 件が、移動先フレームでの照合に失敗し、DP に渡る前に除外されました。** `match_complete` の勝者 A/B 確定は E4 対照の 25 点から 0 点になりました。 [除外処理](https://github.com/Motoki0705/tennis-lab/blob/12d0555a8d5ba5331f6a9d0330149078a5346954/src/tennis_scene/analytics/point_outcome/sequence/perturbations.py#L170) · [train 診断](https://github.com/Motoki0705/tennis-lab/blob/12d0555a8d5ba5331f6a9d0330149078a5346954/outputs/e003/diagnosis.json)

| train の例 | E4 対照 | ±1・seed 42 |
|---|---|---|
| `clip_000` の勝者 | 169・274 フレームのバウンドを保持。終端 `net_error`、勝者 A を確定 | 170・273 に移した両バウンドを除外。残った隣接イベントの `link_hold` は通るが、局所判定は `intercepted_before_bounce`。DP に A/B 両方が残る |
| `clip_009` の開始・再試行 | 85 フレームの初回サーブと 606 フレームの再試行を保持 | 初回サーブとレットを除外。605 フレームのサーブを開始と確定し、参照開始との差 520 フレームが採点窓の 25 フレームを超える。再試行の照合自体は成功し、誤った再試行番号 `0` が確定する |

train 47 クリップで、測定が連続し同種の速度変化が一意に対応した 354 組を使い、クリップ単位で 2,000 回再標本化しました。絶対時刻差の 95 パーセンタイルの片側 95% 上限は、全体で **3 フレーム**、バウンドで 2、打球で 4 でした。これは対応が取れた接触に対する暫定較正です。 [較正結果](https://github.com/Motoki0705/tennis-lab/blob/12d0555a8d5ba5331f6a9d0330149078a5346954/outputs/e003/calibration.json)

**親の判断が必要です。** 固定の評価入口では、除外された接触の時刻と種類が下流に届きません。E4 のシード・移動先・既存の採点・照合記録を維持したうえで、照合前の編集済み候補を E003 の区間判定へ渡す変更を許可するか、判断をお願いします。この案では、移動前の時刻や参照値を区間判定に使いません。

- 実行 HEAD は `12d0555a8d5ba5331f6a9d0330149078a5346954`、branch は `codex/parent-3491-issue-3495-e003`。実装、commit、push、候補評価は未実施です。
- train・両モードの全ベースラインは、固定入力の SHA-256 を照合して起動済みです。job ID は `20261205T000248Z_582b5dd1b102_e003-baseline`。全条件の再現一致は未確認です。 [実行コマンド](https://github.com/Motoki0705/tennis-lab/blob/12d0555a8d5ba5331f6a9d0330149078a5346954/outputs/e003/evaluate.sh)
- 出力 SHA-256 は診断 `bd34af2f8bb9782674c3a3fdaaf4abb4dbc1c6adad3ae449c37cc18c79705c8e`、較正 `fb2587001e8ef8306af131c0e573594cef3ef58f1fe9b30cde69c12c8858bbf7` です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}