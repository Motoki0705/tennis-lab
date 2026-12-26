# 多視点疑似教師を用いた単眼テニス映像からの選手の全身動作とボール軌道の同時3次元復元

**[論文草稿を読む（PDF）](build/main.pdf)** ・ [原稿の入口](main.tex) ・ [研究課題 #4891](https://github.com/Motoki0705/tennis-lab/issues/4891)

3次元の復元精度は、軟式テニスのダブルス1試合を学習用と検証用のクリップに分けて測った**暫定値**です。モデル選択と後処理の調整にも同じ検証集合を使いました。別試合での3次元精度と最終テストは未評価です。

## 原稿を編集する

[main.tex](main.tex) で題目と章の順序を指定し、[preamble.tex](preamble.tex) で用紙、余白、見出し、画像の検索先などを設定します。

| 編集するもの | ファイル |
|---|---|
| 概要と本文 | [概要](chapters/abstract.tex) ・ [1 はじめに](chapters/introduction.tex) ・ [2 関連研究](chapters/related_work.tex) ・ [3 提案手法](chapters/method.tex) ・ [4 データセットの構築](chapters/dataset.tex) ・ [5 実験結果](chapters/results.tex) ・ [6 アブレーション実験](chapters/ablation.tex) ・ [7 結論](chapters/conclusion.tex) |
| 図 | [figures/](figures/) に図ごとの TeX を置きます。図1は [method_overview.tex](figures/method_overview.tex) で TikZ を使って描いています。 |
| 画像 | [images/](images/) に PDF、PNG、JPEG などの素材を置き、図の TeX から `\includegraphics{court.png}` のようにファイル名で読み込みます。 |
| 表 | [tables/](tables/) に表ごとの TeX を置きます。下の出典表から各ファイルに移れます。 |
| 付録 | [appendix/index.tex](appendix/index.tex) に掲載順を指定します。付録が空のときは見出しもページも出ません。 |
| 参考文献 | [references.tex](references.tex) の `thebibliography` を編集します。文献一覧は付録の後、原稿の末尾に出ます。 |

図や表は掲載する章から `\input{figures/method_overview}` のように、`main.tex` のあるディレクトリを基準に読み込みます。付録を追加する場合は、例えば `appendix/implementation.tex` に `\section{実装の詳細}` から始まる本文を書き、`appendix/index.tex` に `\input{appendix/implementation}` を加えます。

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
