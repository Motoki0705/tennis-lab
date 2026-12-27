# 多視点疑似教師を用いた単眼テニス映像からの選手の全身動作とボール軌道の同時3次元復元

**[論文草稿を読む（PDF）](build/main.pdf)** ・ [原稿の入口](main.tex) ・ [研究課題 #4891](https://github.com/Motoki0705/tennis-lab/issues/4891)

3次元の復元精度は、軟式テニスのダブルス1試合を学習用と検証用のクリップに分けて測った**暫定値**です。モデル選択と後処理の調整にも同じ検証集合を使いました。別試合での3次元精度と最終テストは未評価です。

## 原稿を編集する

[main.tex](main.tex) で題目と章の順序を指定し、[preamble.tex](preamble.tex) で用紙、余白、見出し、画像の検索先などを設定します。

| 編集するもの | ファイル |
|---|---|
| 概要と本文 | [概要](chapters/01_abstract.tex) ・ [1 はじめに](chapters/02_introduction.tex) ・ [2 関連研究](chapters/03_related_work.tex) ・ [3 提案手法](chapters/04_method.tex) ・ [4 データセットの構築](chapters/05_dataset.tex) ・ [5 実験結果](chapters/06_results.tex) ・ [6 アブレーション実験](chapters/07_ablation.tex) ・ [7 結論](chapters/08_conclusion.tex) |
| 図 | [図1 単眼映像からの復元と軌跡](figures/rally.tex) ・ [図2 トークン化と速度推定](figures/method_overview.tex) ・ [図3 多視点からの教師作成](figures/dataset_pipeline.tex) |
| 図の素材 | [復元と選手の拡大図](images/rally/) ・ [入力と出力](images/flow/) ・ [2次元観測の描画](figures/observation.tex) ・ [多視点の処理](images/teacher/) ・ [共通の色と矢印](figures/style.tex) |
| 表 | [tables/](tables/) に表ごとの TeX を置きます。下の出典表から各ファイルに移れます。 |
| 付録 | [appendix/index.tex](appendix/index.tex) に掲載順を指定します。付録が空のときは見出しもページも出ません。 |
| 参考文献 | [references.tex](references.tex) の `thebibliography` を編集します。文献一覧は付録の後、原稿の末尾に出ます。 |

図1は概要と第1節の間に固定し、入力カメラの校正を使った透視投影で描いています。図2と図3は各章から読み込むTikZのフローチャートです。画像や数値は原稿に同梱しており、再組版にモデルや動画は不要です。

## 図の出典と読み方

### 図1・図2の単眼推論

[研究 #4891 の E029](https://github.com/Motoki0705/tennis-lab/blob/f19adf3b22e33ebc774c62c45b49cc0e8fcaebcc/src/tasks/mono_scene_fm/inference/euler.py) の検証例 `match001-v1 / clip_033-cam1` を使いました。テスト映像は使用していません。

- `e029-vjepa-comb` の学習シード42、最終EMA、生成シード0です。学習は `20261224T133419Z-af1c`、評価は `20261225T040303Z-5332` です。表の2シード平均とは区別しています。
- Drive の `outputs/mono_scene_fm/evaluate/fm-evaluate-group/20261225T040303Z-5332/e029-vjepa-comb/predictions/clip_033-cam1.npz` と固定後処理 `post2-a1024` への入力の SHA-256 はともに `c0f42cfab349fb1b1f89d48277753e8bd3ad4f371013e44c0f1a1cded1ed9b7a` です。図1と図2の出力に使った補正後の予測の SHA-256 は `ce34816fbda71534e36fa0964be7408229a57c91068f13efe84d3afbb8c80163` です。
- 30 Hzの時刻番号は0始まりです。図1は時刻125〜197（元映像のフレーム250〜394）。球の線は全時刻を順につなぎ、奥側で推定Yが最大になる時刻168で色を変え、各区間で3時刻ごとに点を打っています。点の半径は視認のため拡大しています。打球時刻の推定精度を示す図ではありません。点線は球をコート面に下ろした位置と高さの手掛かりです。左の上面図は同じ区間の4人の骨盤のXY座標で、手前の選手を下側に描きました。
- 上段は [GVHMRの図1](https://arxiv.org/pdf/2409.06662#page=1) の表示方法を参考に、元動画の切り出しと各選手の推定姿勢を並べました。番号1〜4はモデルの選手枠に対応し、時刻は順に125、133、169、155です。身体はSMPL-Xの回転・体型・配置倍率の推定値を使い、評価と同じ骨盤基準で配置しました。拡大図の右側は下段の色枠に対応するメッシュを同じ方向から拡大したものです。ラケットはモデルの出力に含みません。
- コートは幅10.97 m、長さ23.77 mで、中央が原点です。カメラ中心は入力の校正から求めたコート座標（−6.565, −18.530, 2.939）m。入力の内部・外部パラメータでコートと球、身体の全頂点を画像平面に投影し、原動画と同じ画素縦横比に戻しています。
- 図2の重ねた入力は時刻117、121、125のモデル入力画像です。時刻125の検出点には、入力の骨格 `m001-skeleton-v2` と球 `m001-ball-i935-v1` の有効な観測を使いました。出力側は時刻125の身体と図1と同じ区間の球軌道です。
- 図2下段の選手1は全コマで映像時刻125に固定し、生成途中の状態を4回更新ごとに描いています。各更新段の姿勢・体型・配置倍率を使い、比較のため骨盤位置を揃え、視線方向と縮尺を固定しました。5体目は最終更新直後です。右端のシーンには後処理を適用しています。
- 途中の状態は、同一の重み・観測・乱数で推論した [記録用の実行](https://github.com/Motoki0705/tennis-lab/blob/587ac632be74f3ad42dc12e6f19779886c88a44b/src/tasks/mono_scene_fm/inference/trace.py)（LSF 4921、`20261226T095609Z-557a`）から取得しました。`states.npz` の SHA-256 は `ada398d97dce3a20bf26f2f26f117add0651de03480cd858261b8dc94892a7bf` です。16回更新後の全6配列が元の予測とビット単位で一致しました。
- 図2のトークン列と矢印の表現は [DINOの図2](https://arxiv.org/pdf/2203.03605#page=6) と [RF-DETRの図2](https://arxiv.org/pdf/2511.09554#page=4) を参考にしました。演算と形状は [実験時のTransformer実装](https://github.com/Motoki0705/tennis-lab/blob/f19adf3b22e33ebc774c62c45b49cc0e8fcaebcc/src/tasks/mono_scene_fm/models/transformer.py) に対応します。格子と色付きの四角は配置を説明するために間引いた模式表示です。入力例は208フレーム、映像格子104枚、動的トークン1040個と静的属性4個です。

### 図3の多視点処理

[研究発表資料V6](https://github.com/Motoki0705/tennis-lab/releases/tag/tennis-scene-presentation-v6) の通常版スライド4の構成と素材を使用しました。`assets/04-pipeline/steps.mp4` のフレーム91（元映像のフレーム250）を6枠に分け、校正図には `calibration.png` を使いました。コート検出だけはV6の区間先頭の静止画です。映像の明るさ、球や線の強調、表示用の身体の簡略化はV6に従います。球はAI注釈、骨格は観測した関節です。「身体の復元と配置」は同じ時刻の4人の多視点疑似教師を描いたものです。右上ではカメラ1の映像と多視点再構成を対にしています。

付録を追加する場合は、例えば `appendix/implementation.tex` に `\section{実装の詳細}` から始まる本文を書き、`appendix/index.tex` に `\input{appendix/implementation}` を加えます。

## 表の出典

[研究記録の固定版](https://github.com/Motoki0705/tennis-lab/tree/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments) と [学習設定](https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/src/tasks/mono_scene_fm/configs/experiments.json#L2-L108) に対応します。表は TeX 内のラベルで検索できます。

| 見出し・表ラベル | 対応する記録 |
|---|---|
| データセットの構築 [`tab:dataset-sources`](tables/dataset_sources.tex) | [試合の入力・教師と時刻数][match]、[Webの種目別内訳][split]と[採用区間][web] |
| 選手と球の3次元復元精度 [`tab:results-match`](tables/results_match.tex) | [後処理前後の値と差の区間][result]、[後処理用の球検出][post] |
| Web映像の再投影 [`tab:results-web`](tables/results_web.tex) | [観測を隠す手順][hide]、[隠した点の誤差][reprojection] |
| 生成方式と時系列損失 [`tab:ablation-generation`](tables/ablation_generation.tex) | [直接回帰・FM・拡散モデル][gen]、[時系列損失の有無][temporal] |
| 単眼観測と再投影残差 [`tab:ablation-input`](tables/ablation_input.tex) | [映像のみ][gen]、[骨格][pose]、[球検出][ball]、[特徴の変更][features]、V-JEPA の [映像のみ][video] と [骨格併用][skeleton] |
| 球の視線・関節損失・学習量 [`tab:ablation-components`](tables/ablation_components.tex) | [基準と視線][ray]、[関節損失][fk]、[両方を使用][result]、[学習22本][half] |

- 試合の `match001-v1` では、入力視点を含む多視点映像から疑似教師を作りました。同一カメラの校正にはテスト区間の白線も含まれます。[集計手順][metrics]では4視点をクリップ内で平均し、検証11クリップを等重みで扱います。球・骨盤の誤差はコート座標系での3次元距離（m）、MPJPE は骨盤相対の22関節の平均位置誤差（mm）です。
- 実験結果の表は学習シード42・43の評価値の平均、アブレーションの表はシード42の後処理前です。概要の値は `comb` の後処理後に対応し、球検出は生成入力に `i935`、補正に `a1024` を使います。
- Web映像 `web-fixed34-v1` の表は2次元の再投影誤差（px）を示します。Web併用では床面に対する罰則と総更新数も変わります。
- 追加収録の[3カメラ映像から作成した疑似教師][pilot]は、[掲載モデルの学習には使っていません][plan]。強化学習（GRPO）は未実施の拡張案です。

## #4891 のデータ更新を反映する

1. 「データセットの構築」で入力と教師の版、試合ごとの分割、校正・除外条件、欠測の扱い、表の件数を照合します。生成・補正の条件が変わった場合は「提案手法」も更新します。
2. 同じ版・分割で評価した「実験結果」と「アブレーション実験」の表、差の区間、本文の解釈をまとめて差し替えます。再評価していない条件を残す場合は旧版の結果と明記します。
3. 概要・結論とこの出典表を更新し、PDFを再組版します。

## PDFを再組版する

日本語対応の TeX Live（LuaLaTeX、LuaTeX-ja、和文フォント、[使用パッケージ](preamble.tex)）と `latexmk` を用います。`paper/mono_scene/` で次のコマンドを実行します。

```bash
latexmk
```

[latexmkrc](latexmkrc) が出力先を `build/` に設定します。初回はこのディレクトリを自動で作り、引用や相互参照が解決するまで LuaLaTeX を繰り返します。変更後も同じコマンドで再組版できます。PDF は [build/main.pdf](build/main.pdf)、ログは `build/main.log` に出力され、補助ファイルと SyncTeX ファイルも同じ場所にまとまります。

エディタでは `main.tex` を親ファイルにして、原稿のディレクトリで `latexmk` を実行する設定を使います。PDF ビューアの参照先も `build/main.pdf` に合わせてください。

[match]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E009.md?plain=1#L24-L50
[split]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E026.md?plain=1#L6-L10
[web]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E026.md?plain=1#L72-L84
[result]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E029.md?plain=1#L120-L154
[post]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E020.md?plain=1#L211-L237
[hide]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E026.md?plain=1#L246-L254
[reprojection]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E029.md?plain=1#L191-L213
[gen]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E003.md?plain=1#L50-L73
[temporal]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E007.md?plain=1#L28-L45
[pose]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E009.md?plain=1#L165-L183
[ball]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E012.md?plain=1#L62-L85
[features]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E013.md?plain=1#L42-L65
[video]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E005.md?plain=1#L94-L110
[skeleton]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E011.md?plain=1#L24-L39
[ray]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E015.md?plain=1#L59-L65
[fk]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E022.md?plain=1#L44-L52
[half]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E017.md?plain=1#L34-L41
[metrics]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/src/tasks/mono_scene_fm/training/README.md?plain=1#L172-L206
[pilot]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E028.md?plain=1#L748-L768
[plan]: https://github.com/Motoki0705/tennis-lab/blob/2e5047b29bf46bc73a2c204950abed7046a838cb/knowledge/research/4891-qwen4-fm/experiments/E031.md?plain=1#L1-L3
