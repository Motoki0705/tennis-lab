# 研究の現在地

- 研究issue: #3277（合意 2026-12-03、固定条件は本文「指標」以下）。研究ループの子: #3308。評価の準備の子: #3307。
- 取り込んだ成果: E014（G90F45）。最終testで採否規則を満たし（2026-12-03、[E014 の最終test](experiments/E014.md#最終test2026-12-03)）、取り込みの子 #3403 の PR #3404 で main に入れた（merge commit `8c7697a6f3676145aa21de2f652750f376d2ce2d`、2026-12-03）。
- 記録branch: `codex/research-meiji-player-gap-heading`。現在の draft PR #3424（終了時の記録PR）。付随する記録PR #3309 は merge 済み。
  - 記録branchは worktree `parent-3277-issue-3308-primary` に置き、#3308 の `primary` に予約した（予約の起点 `ad25b7ea`）。補助ワーカーは予約の起点を含むcommitからしか始められないため、実験は、記録branchに最新の main をmergeしたcommitから始める。
- 現在のbest: E014（G90F45、E008 の上に局所的な配置し直し、E015 で独立に再現、最終testで `eligible=true`）。実行commit `dded860a3caec44aceab5609a3c1347e408f3de3`。
  - 合意した指標の値は E008（E005＋E007、E011 で再現、実行commit `849cdea7e6d973dab28ce6278d59cf8aaeead43b`）と同じ: mesh可用率 99.912%（+0.247 pp）、消失区間 13（−33）、向きと副指標は差0（固定点の再投影 P95 だけ −0.008 px）。
  - E008 への上積みは主指標の外にある: 弱い参照の135°以上 24→13、置き換えた5区間の前後の反転を映像で確認。
- v6 validation の baseline（評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`、#3317）は次のとおり。
  - mesh可用率 99.665%（36,258 / 36,380 player-frame）、消失46区間、幾何参照と135°以上 22 frame、heading P95（clip平均）17.004°。
  - 副指標: heading中央値 4.632°、固定点の再投影P95 11.769 px、ターンのピーク差P95 7.928 frame、振幅比P10 0.584。
  - v5 の同じ評価では、mesh可用率 98.068%（欠落703）、消失47区間。v6 では長い未確定区間の大半が解消したとみられ、残る欠落は短い区間に散らばっている（平均2.7 frame/区間）。
- 完了: E001（v6 validation の欠落と135°の内訳診断、[記録](experiments/E001.md)）。
  - 欠落122 frame・46区間のうち、⑤ mesh 再投影棄却が82 frame（すべて 40 px 超のカメラが1台だけ）、④ GVHMR 保存範囲の外が24 frame、② ID対応が6 frame。
  - 135°以上の22件は、原因を判定できなかった。
- 完了: E002（H002、外れた1台をゲートの判定から外す、[記録](experiments/E002.md)）。
  - 採否規則は適格（mesh可用率 +0.225 pp、消失区間 −20、向きと副指標は差0）。
  - 向きの指標は共通部分で計算されるため、回収した frame の向きは採点されていない。親が弱い参照で確かめたところ、回収82 frameの約4割が90°以上ずれていた。前後の採用 frame の向きと90°以上食い違う frame も9件あった。
  - 親の判断: そのままは採用しない。一貫性の条件を加えた E005 で改良する。
- 親の品質確認（2026-12-03 から、回収系の実験に課す。採否規則は変えない）:
  - 回収した frame の向きが、前後の採用 frame の向きから90°以上ずれる件数が0であること。
  - 回収した frame の弱い参照での誤差の率が、前後の採用 frame と同等以下であること。
  - 規則が測らない回収 frame の品質について、主張チェックリストに沿って根拠を求めるもの。成果を人間に知らせるときに、この確認の結果も伝える。
- 完了: E003（H002、外れた1台を除いて配置をやり直す、[記録](experiments/E003.md)）。
  - 採否規則は適格（mesh可用率 +0.192 pp、消失区間 −14）。残りの視点の残差は E002 より小さかった。
  - やり直した yaw が不安定で、前後の向きと90°以上食い違う frame が4件、隣の frame との135°以上の急変が3辺あった。親の品質確認に通らず不採用。
- 完了: E004（H003、GVHMR 保存範囲の1 frame外で保存姿勢を保持、[記録](experiments/E004.md)）。
  - 規則で不採用。対象の22件は全件ゲートを通り品質も良かったが、保持行を区間の fit に入れたため、対象外の clip_012 P3 で mesh 6件の欠落と135°以上1件が出た。
- 完了: E005（H002、E002＋前後の向きとの一貫性の条件、[記録](experiments/E005.md)）。
  - 規則に適格で、親の品質確認も通った。採用候補。
  - 弱い参照で大きくずれる回収 frame は、前後の採用 frame もずれている区間にあり、もともとの向きの誤り（H008）を引き継いでいる。
- 完了: E007（H003、既存の fit を固定して GVHMR 保存範囲の1 frame外を配置、[記録](experiments/E007.md)）。
  - 規則に適格で、親の品質確認も通った。採用候補。対象22件をすべて回収し、対象外は基準とバイト一致した。
  - 回収22件のうち12件は強い参照で採点でき、参照との差は最大21.5°だった。
- 完了: E006（H005、向きの誤差の内訳と配置設定の感度、[記録](experiments/E006.md)）。
  - H005 は棄却。大きな誤差は、区間端や ±π ではなく、速い旋回と胴体軸のずれに伴っていた。
  - 既存の配置設定6条件は、どれも採否規則に適格ではなかった。S6（向きの時間項なし）は P95 を0.346°下げたが、135°以上を新たに6行作った。
  - 次の仮説として H009〜H011 を加えた。H009・H010 は参照と同じ手がかりを fit に使うため、構成上の改善を区別して確かめる。
- 完了: E009（H011、速い旋回の付近だけ向きの時間項を弱める、実装前の事前診断、[記録](experiments/E009.md)）。
  - H011 は棄却。新しく135°以上になる行も旋回の付近にあり、角速度では分けられなかった。
- 完了: E008（E005＋E007 の組み合わせ、[記録](experiments/E008.md)）。
  - 規則に適格。回収90行は単独の出力と、残りは基準とバイト一致し、加法的だった。親の品質確認も通った。消失側の最終候補とする。
- 完了: E010（H009、肩の無向の軸を fit に加える、[記録](experiments/E010.md)）。
  - 3設定とも不適格。heading P95 は下がり、使わない腰の参照でも改善したが、135°以上と mesh の新規棄却が増えた。
  - 新しく135°を超えた行は、すべて基準で mesh の前方が参照と約180°逆の区間にあった。向き側の改善には、まず反転（H010）を直す必要がある。
- 完了: E011（E008 の独立した再現、[記録](experiments/E011.md)）。
  - 全指標・判定・回収行の集合・候補の NPZ が E008 と一致した。基準と reference を評価commitで作り直しても同じ出力だった。
  - 弱い参照で90°以上の回収行15行は、14行が基準 mesh 自体の向きが誤った区間（新たに clip_024 P1 f224〜236 を含む）、1行が参照の1 frame の外れ値だった。回収した向きは前後の基準の時間補間と1.2°以内（境界保持の1行は5.6°）。
- 完了: E012（H010、反転の区間の診断と映像による確認、[記録](experiments/E012.md)）。
  - 強い参照の135°以上22行の内訳は、映像で mesh の誤り11行、参照の誤り4行、判別不能7行。向きの主指標の135°以上は、参照の誤りも数えている（評価は固定条件なので変えず、最終報告で伝える）。
  - 判定できた23区間は、配置後の mesh と保存 GVHMR の差で完全に分かれた。H012 を立てた。
- 完了: E013（H012、GVHMR からの補正 yaw の超過に罰則、[記録](experiments/E013.md)）。
  - 3設定（45°・60°・90°）とも不適格。R02・R22 の135°以上11行のうち7〜8行が直り、参照の誤りの9区間は変わらなかった。
  - 罰則を区間全体の fit に入れたため、対象外の clip_012 P3 f784 が新たに135°を超え、ゲート境界の10〜16行が新たに棄却された。補正 yaw 45〜60°では、GVHMR が誤り mesh が正しい場面もあった（clip_029 P6）。
  - H013 を立てた（変更を、mesh と GVHMR がほぼ逆を向く区間の局所的な配置し直しに閉じる）。
- 完了: E014（H013、mesh と GVHMR がほぼ逆を向く区間だけを E008 の後段で配置し直す、[記録](experiments/E014.md)）。
  - 両設定とも基準比で適格（値は E008 と同じ）。E008 と違う行は G90F45 で65行だけで、残りはバイト一致（親も独立に照合）。新規棄却0。
  - 置き換えた5区間は映像で改善し、悪化0。弱い参照の135°以上 24→13、90°以上 76→53。
  - 強い参照の135°以上は22のまま。R02 はゲートで戻り、R22 は旋回の規則で除外された。E008 への上積みは、合意した主指標の外（弱い参照と映像）でしか示せていない。
  - 旋回の規則（GVHMR 自体が前後8 frame で90°以上回る区間を除外）は validation の映像に合わせて作った。
  - 親の採用条件を満たしたので、G90F45 を最終候補の予定にした（事前登録の同点規則）。
- 完了: E015（E014 の G90F45 の独立した再現、[記録](experiments/E015.md)）。
  - 全指標・判定・clip 別の値が E014 と一致した。候補 NPZ は E014 と、無効対照は E008 と、基準と reference は E002 と、各11本で SHA-256 が一致した。
  - E008 から変わった65行の集合も一致し、残りはバイト一致した。映像の独立判定でも、置き換えた5区間の悪化は0だった。
  - コードの確認で、評価の段階の記録（`StageRecorder`）が置き換え前の回転を使う不一致が見つかった。採点と本番の出力には影響しないので、取り込みで直す。
- 次の一手:
  - E011 の再現を人間に知らせた（2026-12-03、#3277 の通知コメント 7368956315、掲示板の info 000661b42cc202c65129d2997a6a6a69）。
  - test に事前登録できる候補は1つだけ（評価の入口 `preregistration.py` は `## 最終testの事前登録` の JSON ブロックを1つしか受け付けない。合意どおり test は1回）。E008 と E014 を並べて登録する当初の予定は取りやめた。
  - **親の判断: E015 で E014 が再現したので、E014（G90F45）を登録した**（下の「最終testの事前登録」）。理由:
    - E014 は、置き換えた65行のほかは E008 とバイト一致する。validation では合意した全指標が E008 と同値で、E008 の消失側の改善をそのまま含む。
    - 加えて、研究対象の半分である向きの飛びのうち、mesh の前後の反転を映像で確かめて直している（5区間、悪化0）。
    - test で E014 だけが落ちる経路は、置き換えた行が強い参照の135°以上を新たに作る場合（許容損失0）に限られる。validation では、置き換えた行で強い参照の誤差が10°以上動いた行は0。補正 yaw 90°以上の強い参照の行は、15行すべてで GVHMR の方が参照に近かった。
    - 危険: E014 が test で不適格になると、E008 の消失側の改善も test では確かめられない。旋回の規則は validation の映像に合わせて作った。どちらも報告で伝える。
  - **最終testの結果（2026-12-03、1回）: `eligible=true`。** 登録した1候補を基準に対して採否規則（`meiji_player_gap_heading_v1`）で判定した。
    - mesh可用率 98.675% → 99.097%（+0.422 pp [+0.184, +0.686]）、消失区間 57 → 24（−33 [−48, −19]）。
    - 強い参照の135°以上（6）、heading P95（18.000°）、副指標は非劣性（差0、固定点の再投影 P95 は −0.001 px）。
    - 親の判断: 採否規則により E014（G90F45）を採用し、取り込みの子と PR で main に入れる。
  - 取り込みの範囲（親の判断）: E014 の実装commitまでのコードの変更（E005・E007・E014）に加えて、本番の配置設定で G90F45 の8項目を有効にする。合意の変更範囲（「編集できる実装・設定」）の中にある。
  - E015 の終了で予算（実験15件）に達した。test のあとは、最終報告（report.md）、取り込みの子と PR、人間への連絡に進む。
  - 取り込みの結果（PR #3404、2026-12-03 merge）:
    - 標準の GVHMR 経路（`recipe=standard`・`ecpose`）で8項目を既定で有効にした（`src/tennis_scene/configs/body_placement/gvhmr.yaml`）。FastHMR は従来の配置のままで、8項目を明示すると例外になる。
    - 取り込んだ HEAD で、validation 11 clip の候補（8項目有効）と基準（8項目を無効値で明示）の NPZ が E015 と各11/11で SHA-256 一致した（親が再計算）。E015 の bundle の再採点は `evaluation_commit` 以外の全項目が一致した。
    - E015 の指摘（`StageRecorder` が置き換え前の回転を記録する）を直した。局所再配置の採用を配置の処理の内側に移し、本番の組立・段階の記録・Blender 書き出し・候補ランキングが同じ配置を使う。
    - 正式レビューの major 3件（Blender 書き出しとランキングの停止、FastHMR での明示指定の破棄、公開済み v6 の再生手順）は、すべて修正してから merge した。
  - 取り込みで分かった残課題: 公開済み multiview-v6 は8項目が無い設定で作られている。評価の再生は公開物に無い設定項目を明示の override で求め、採点の基準は空の override の再生に限るので、採点の基準は評価commit `9bdf7f64` の checkout で作る必要がある。G90F45 を基準にしてこの評価で次の研究をするには、v6 の再生成か評価の再合意が要る。
  - 外部知識は入れない（E013 の時点の判断）。
  - 報告で伝えること:
    - E014 の E008 への上積みは、合意した主指標の外（弱い参照と映像）でしか示せていない。
    - 向きの主指標の135°以上には、参照の誤りも含まれる（E012 の内訳）。
    - H008（弱い参照の frame の向きの誤り）の改善は、E014 の弱い参照の集計で示した。
- 評価の入口の制約: 再実行するのは身体配置とSceneResultの組立だけで、T2追跡・代表視点・GVHMR は公開物で固定される。カメラ間のID対応を変える実験はこのままでは評価できず、必要になったら固定条件の変更として人間と再合意する。
- 開始時の外部知識調査: 完了（2026-12-03、Opus 読み取り専用、論文8本）。候補は `hypotheses.md` に出典付きで入れた。
- 予算: 実験15件・3週間（2026-12-23 まで）・並列3、GPU 0。消費は実験15件（E001〜E015 完了）。予算に達した。評価の準備は予算に数えない（固定条件の準備のため）。
- 昇格時の注意（掲示板 000661b1bfb75545a4d47e8fabc2397b、Maxwell、2026-12-03）: knowledge ノードを追加する記録PRは、merge直前に最新の main を取り込み、`kg_validate.py --check-summary --base-ref origin/main` で番号の重複が無いことを確かめる。重複したら未mergeの側を次の番号へ振り直す。
- 停止判定: 予算（実験15件）に達したので、新しい実験は投入しない（2026-12-03）。最終testと取り込み（PR #3404）は完了。付随する記録PR #3309 は merge 済み（merge commit `e5323fdc4b5aa6f52fa5fd895e2fe0815c258c91`、run ノード5件を昇格）。最終報告（report.md）とまとめの group ノードを、研究ループの子 #3308 を閉じる記録PRで作る。

## 最終testの事前登録

- 登録日: 2026-12-03。登録者: 親（Damian）。この登録で test を1回実施した（結果は [E014 の最終test](experiments/E014.md#最終test2026-12-03)）。
- 候補: E014 の G90F45（[E014](experiments/E014.md)、[E015](experiments/E015.md) で独立に再現）。1候補だけを登録する（理由は上の「次の一手」）。
  - checkpoint: なし。学習したモデルは変えない。T2追跡・代表視点・GVHMR は公開 v6 で固定。
  - config: 下の JSON の `placement_overrides`（E008 の4項目＋局所的な配置し直しの4項目）。
- 合意の版: #3277 本文の固定条件（合意 2026-12-03）。採否規則 `meiji_player_gap_heading_v1`。基準は公開 v6 の設定（override なし）の再生。
- 実行条件:
  - 評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28` の clean な checkout（`parent-3277-final-test-evaluation`）で、reference・基準の再生・採点をする。
  - 候補commit `dded860a3caec44aceab5609a3c1347e408f3de3` の clean な checkout（`parent-3277-final-test-candidate`）で、候補を再生する。
  - 各呼び出しに `--preregistration-commit <この state.md を含む commit>` と `--preregistration-path knowledge/research/meiji-player-gap-heading/state.md` を付ける。採点は下の `evaluation_command` にこの2つを足したものだけを実行する。
  - CPU のみ（`CUDA_VISIBLE_DEVICES=`、スレッド2）。データは multiview-v6、D0 評価manifest の test 11 clip。
- 回数: 1回。採点の結果を見る前に処理が失敗した場合は、原因と再実行を記録する。採点の結果を見た後は、登録も候補も変えずに、その判定を最終とする。

```json
{
  "experiment_id": "E014-G90F45",
  "commit": "dded860a3caec44aceab5609a3c1347e408f3de3",
  "placement_overrides": {
    "exclude_single_outlier_view": true,
    "outlier_view_heading_window_frames": 8,
    "outlier_view_heading_max_deg": 45,
    "gvhmr_boundary_hold": "fixed_endpoint",
    "gvhmr_flip_refit_seed_deg": 90,
    "gvhmr_flip_refit_grow_deg": 90,
    "gvhmr_flip_refit_max_deg": 45,
    "gvhmr_flip_refit_sigma_deg": 10
  },
  "decision_rule": "meiji_player_gap_heading_v1",
  "evaluation_command": [
    "-m",
    "src.tennis_scene.evaluation.body_placement",
    "score",
    "--split",
    "test",
    "--benchmark",
    "/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6",
    "--reference",
    "/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3277-final-test-evaluation/final-test/reference",
    "--baseline",
    "/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3277-final-test-evaluation/final-test/baseline",
    "--candidate",
    "/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3277-final-test-evaluation/final-test/candidate",
    "--output",
    "/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3277-final-test-evaluation/final-test/report.json"
  ]
}
```
