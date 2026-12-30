# ステップごとの推定を見るページ

生成の 16 ステップそれぞれの推定 `x̂₁` を、映像への重ね描きと 3D のコートで見る。描くのはブラウザで、ステップや時刻のつまみにすぐ追従する。

**選手が写る。repo・Drive・公開の場所に置かない。**

## 作る

```bash
P="python -m src.tasks.mono_scene_fm.selfcorrect.steps_page.build --data DATA"
$P --list                                    # tables だけあれば動く。取ってくる推定と描いた映像の一覧
$P --root VERSIONS --adopted MANIFEST --output PAGE
```

`DATA` の置き方は [build.py](build.py) の冒頭。リンクでよい。`MANIFEST` は採用した教師の版の `inputs/manifest.json` で、元の映像の場所に使う。CPU だけ。`node` が要る。

- 視点は `tables` が選んだものから、[choice.py](choice.py) の決まりで 001・006 とも最大 6 本を取る。手では選ばない。
- 画面の数値は、集計した `steps.json` の値だけ（[numbers.py](numbers.py)）。ページは丸めて並べるだけで、誤差を計算し直さない。例外は「止めた時刻での動き」に添える正解までの距離で、これはその図の点から出す。
- `steps.json` にない値があれば、その名前をページにも書く。
- 途中の重みや描いた映像がまだない時だけ、`--without halfway`・`--without pictures` で外す。付けずに欠けていれば止まる。

## 作る時に確かめること

どれかが外れると、何も残さずに止まる。

| 確かめ | 許す差 |
|---|---|
| 選んだ視点の全部のステップと最後を採点し直し、`steps.json` の値と比べる。推定と数値が同じ生成のものだと分かる | `steps.LIMITS`（[同じジョブの中](../steps.py)の許す差） |
| 主の最後の平均と、`tables` の値。別のジョブの同じ生成なので、違いの大きさを「読み方」に書く。1 ステップ目がビット単位で同じかも、`steps.json` から写す | `steps.ACROSS`（[決まり](../../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#別のジョブとの照合-1729-に変更)） |
| ステップ 16 の推定と、最後の状態 | 1 mm |
| ページの投影（`static/scene.js`）と、採点の投影 | 1 px（[check.mjs](check.mjs)） |
| 1 ファイルの大きさ | 32 MiB |

点は 1 mm に丸める。画面での差は 0.1 px ほど（作る時に表示する）。

## 作り物のデータ

`DATA` に `TRIAL` というファイルがあるものは、画面を試すための作り物。`--trial` を付けた時だけ読み、ページの上に「試しのデータ」と出す。付け忘れても、逆に本物に付けても止まる。
