# #2992 ボール3Dの被覆と Auto の再生確認

[事前登録](evaluation-plan.md) に候補、選択規則、固定 split と費用を記録した。
C6 の保存済み試験出力で入れ替え診断を確認し、同期軸・来歴修正を取り込んだ版で全長のチャンク検出を完了した。
[候補証拠の保存と CPU 再生の設計](candidate-evidence.md)

## 全長チャンクの検出

4台の共通区間（−0.334〜1,946.795秒）を1つの整数フレーム軸に載せ、
116,711フレームを33チャンクに書き出した。書き出しと入力照合は CPU ジョブで12,744.8秒、
媒体は約7.30 GiB。i935 の重みを固定し、4台の全チャンクで検出と現行2D点選択が完了した。
GPU half の枠を占有した時間は約5,908.6秒で、検出と2D点選択の実行は5,703.0秒だった。
保存済み descriptor で閾値前の8スロットを確認した。
[全長チャンクの記録と固定入力](full-chunk-evidence.json)

全長チャンクの候補比較は [CPU 比較の実装・検証方針](sweep-protocol.md) の順に行う。
`DETECTOR_RUN` に固定の全長チャンク成果物、`ALIGNMENT` に固定カメラ校正 descriptor、
`REFINER_CHECKPOINT` に固定 Refiner の重みを指定する。C6 修正後の実装
`d77c27dda1d9fc59a244a57e3792d6924fe8b59a` を使う。

```bash
TENNIS_REPO="$PWD" DETECTOR_RUN="$detector_run" ALIGNMENT="$aligned_cameras" \
  REFINER_CHECKPOINT="$refiner_checkpoint" S3_EXPORT="$s3_export" \
  OUT=outputs/auto-ball-coverage-train-val-v1 \
  bash "$record_checkout/knowledge/runs/run-i2992-auto-ball-coverage/sweep-repro.sh"
```

## C6 試験区間での CPU 確認

150–450 s の v5 train 10本・val 1本に、対応する C6 窓の検出器ボールを差し替えた。
どちらも v5 の選手・C3 の S3 と同じ試合設定で `analytics.point_rule.v3` を実行した。
表の着地・返球は、区間内の実観測フレーム数と、すべて実観測した区間数を示す。
[train/val 別の集計と入力ハッシュ](pilot-train-val.json)

| ボール | 3D再現率 | 位置誤差 中央値 / p90 | 着地までの実観測 / 完全な区間 | 返球までの実観測 / 完全な区間 | 点の照合 | サーブ試行の照合 |
|---|---:|---:|---:|---:|---:|---:|
| v5 注釈 | 7,676/7,676 | 0.000 / 0.000 m | 527/527・12/12 | 838/838・11/11 | 11/11 | 13/14 |
| C6 検出器 | 3,318/7,676 (43.2%) | 0.199 / 0.719 m | 396/527・0/12 | 453/838・0/11 | 11/11 | 5/14 |

件数は「判定 / 正解 / 誤確定」。v5 の終了原因の判定7件には、最低確信度 high の参照がなく照合できない2件を含む。
C6 検出器では試行6件のうち5件を照合でき、残る1件は番号と結果の判定が保留だった。

| ボール | サーブ番号 | サーブ結果 | 終了原因 | 得点チーム |
|---|---:|---:|---:|---:|
| v5 注釈 | 13 / 12 / 0 | 13 / 11 / 1 | 7 / 5 / 0 | 7 / 7 / 0 |
| C6 検出器 | 5 / 5 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

表の被覆は v5 11クリップに写した後の値。C6 段階 A の被覆は窓全体で集計している。
ここでは固定 C6 のボールを使い、test は採点していない。
注釈ボールで出た点数とサーブ試行数は、11本すべてで C3 の保存済み observed 結果と一致した。
全58本についても、train 47・val 11本の v5・S3・時刻と C1 参照を事前確認した。
GPU 使用は0秒。

## 再生方法

実装コミット `f3a9ce5ca5477494b236d74b2f4f808d71eb7867` の checkout から実行する。
`S3_EXPORT` は C3 の固定 oracle Auto export (`scope.json`)、
`PILOT_RELEASE` は C6 段階 A の `auto-windows-pilot-v1` のリリースルート。
v5 と参照・設定および両入力の SHA-256 は [replay_inputs.py](replay_inputs.py) が照合する。
必要な analytics 依存が共有 venv にない場合は、ロック版を展開したディレクトリを `PYTHONPATH` に追加する。

```bash
TENNIS_REPO="$PWD" S3_EXPORT="$s3_export" PILOT_RELEASE="$pilot_release" \
  OUT=outputs/auto-ball-coverage-pilot-v1/report.json \
  bash "$record_checkout/knowledge/runs/run-i2992-auto-ball-coverage/repro.sh"
```

全58本の候補比較では、[evaluate.py](evaluate.py) を `--pilot-release` の代わりに
`--candidate NAME TRACK SHA256` で起動する。候補ごとにこの引数を繰り返す。
全候補が同じチャンク境界と連続した共通時刻軸を持つことを確認し、集計とクリップ別の採点を新しい JSON に保存する。
`--help` に共通引数を示す。
