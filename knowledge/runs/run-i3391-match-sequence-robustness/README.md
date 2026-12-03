# 明治 V6 の全試合 DP の耐性

[C20 #3391](https://github.com/Motoki0705/tennis-lab/issues/3391) は、明治 V6 の系列観測を劣化させ、C15 とレビュー修正後の C18 の全試合 DP を比較する。同じ編集済み入力を両方式へ渡し、採点用の台帳・終端・サーブ参照は両推論の後で読む。劣化は13軸、2水準、3 seed。無劣化と統合用の対照を含め、各バッチ85条件を使う。 [事前登録](plan.md) · [機械用条件](conditions.json)

点の境界が消える劣化は、クリップをまたぐ隣接2点の観測窓を1つにする「境界統合」で測る。その間の未観測時間（7.34〜41.35秒）を欠測として保持する。同じ欠測を付けて区切りを残す対照を置く。点の終端時刻だけが欠ける条件は「終端時刻の欠測」。採点の単位は元の69クリップであり、統合された1つの点候補は開始側に一度だけ対応させる。サーブ試行は各接触の元時刻へ戻す。

## 入力と実行

固定 V6 と C16 の `match-default.json` を使う。C16 は [候補の生成手順](../run-meiji-v6-player-observations/README.md#再現) にある `generate --identity match_default` で取得できる。バッチは入力ピン、事前登録コミット、実行コードを照合する。各条件の編集、元クリップの対応、推論後の採点、CPU 秒とピーク RSS を条件別の JSON へ保存する。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
run=knowledge/runs/run-i3391-match-sequence-robustness
players=outputs/i3391-input/match-default.json
development=outputs/i3391-development
tl parent-local-jobs start --name i3391-development --cpu-slots 1 --memory-mib 2048 -- \
  .venv/bin/python -B "$run/run.py" batch --scope development \
  --players "$players" --output "$development"
```

`batch.json` で開発85条件の終了と収録ハッシュを確認し、次のコマンドで作る `selection.json` をコミットする。固定後は開発時と同じ入力ハッシュの85条件を1バッチで採点する。

```bash
.venv/bin/python -B "$run/run.py" freeze "$development"
git add "$run/selection.json"
git commit -m 'Freeze the match sequence robustness evaluation'
tl parent-local-jobs start --name i3391-final --cpu-slots 1 --memory-mib 2048 -- \
  .venv/bin/python -B "$run/run.py" batch --scope final \
  --players "$players" --output outputs/i3391-final
```

無劣化対照は、[C18 の固定出力](../run-i3353-match-sequence/README.md#固定出力から集計を復元) に対し、C15 と全試合 DP の採点 JSON をそれぞれ照合する。[照合ハッシュ](parity.json) は元ファイルのバイトを C18 の receipt と照合し、各方式のデータから計時だけを除いてキー順を固定した JSON の SHA-256。開発では開発の固定出力を使い、全 split の照合は固定後の対照で行う。
