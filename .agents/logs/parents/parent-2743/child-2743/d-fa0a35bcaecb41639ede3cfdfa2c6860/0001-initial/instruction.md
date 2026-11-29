# #2743 担当impl: player_motion_refinement の実装PR

Issue #2743 本文を読んだうえで、下記の「親が人間と合意した変更点」と「D0の結果」を前提に、後段の人物時系列処理を実装する。ready の実装PRを作り、本文には `Refs #2743` を書く（closingは書かない）。

## 親が人間と合意した変更点（Issue本文より優先）

- 対象データは meiji_4cam `multiview-v5`（読み取り専用）。
- heading・ターン・誤反転・実退出の手動注釈は作らない。評価は注釈を使わない指標で行う。
- 採否の閾値はvalidationで決めてIssueへ記録してからtestを開く。最終採否の前に人間が比較動画を確認する。
- 採用時は標準pipelineへ組み込み、renderer・Blender exportは raw/refined を必須引数で明示選択する。**ただし標準pipelineへの組込とrenderer・exportの改修は、このPRでは行わない**（採否の確定後、かつ並行PRのmerge後に別PRで行う）。

## D0の結果（primary担当のbranch `codex/parent-2743-issue-2743-primary`、HEAD `5259e16a97c0e209626f2d9fe33bee37f94cf7e1`）

`git show 5259e16a97c0e209626f2d9fe33bee37f94cf7e1:knowledge/runs/run-i2743-player-motion-d0/<file>` で読める。特に `design.md`（保存契約・A/Cの適用方法・組込位置）、`README.md`（診断と人工破損用の窓抽出規則）、`evaluation-manifest.json`（評価manifest、SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`）、`body-geometry.json` と `body_geometry_check.py`（63値のbody_poseからネイティブSMPL 69値でのCPU再生成）。

要点: validation 11 clipで、0.20秒以内の補完候補は24区間・86 frameで、すべて身体配置の棄却（root・headingは有効、胴体の再投影残差が40 px超）。物理的な急変候補12件は判定保留。最終headingと幾何参照の差は中央値4.59°・P95 17.45°。B1（後段の誤反転判定）は保留で、このPRでは実装しない。

## 実装範囲

1. **新しいパッケージ**（例 `src/tennis_scene/player_motion_refinement/`、README付き）。raw SceneResult と保存済みbody成果物を入力に、`RefinedPlayerMotion`（`refined_player_motion` v1）を `ClipStore.publish` と `ArtifactCodec` で別成果物として保存する。raw の配列・maskは一切書き換えない。保存契約は design.md に従い、root・heading・pose別のvalid maskと出所（`observed_supported / corrected / recovered / interpolated / predicted / unavailable`。片側predictedは生成しない）、根拠（支持視点、左右source frame、欠落長、補正量、手法、元の棄却理由、IDの曖昧性）、入力のID・SHA、設定、commitを持つ。
2. **A1**: 最終headingへのOne Euro（円周上の差分、元timestampのdt）。**A2**: 最終headingの頑健な時間窓最適化（円周距離・既存品質による重み・物理時間の角加速度正則化。窓0.15/0.30秒×強度3候補）。どちらも `R' = Rz(delta) @ R_court` として適用し、元の傾きと局所姿勢を保つ。保存yawだけを書き換えず、renderer用の補償回転を再符号化し、joints・meshを同じ変換から作る。観測COCO17は上書きしない。
3. **C1**: 同一IDの内部欠落（`Nmax = round(0.20 * fps)` frame以内）で、root位置を線形補間、root回転と局所関節回転をSLERP、固定betas・scaleとネイティブ身体モデルからmesh・jointsを再生成。**C2**: 欠落rootだけを局所GPで補完（観測済みrootと両端は不変、kernel・context長・端点条件は設定で明示）。存在するfieldは動かさない（D0の24件はroot・headingが有効なので、poseとmeshだけが対象になる）。ID不確実・区間境界・clip端・実退出・座標系断絶・体形不一致は埋めず、理由を記録する。mesh頂点を直接線形補間しない。
4. **人工破損harness**（#2743固有）: D0の窓抽出規則で選んだ高品質区間へ、headingスパイク・180度誤仮説・headingのみ欠落・poseのみ欠落・人物状態の欠落（1/3/6/12/30 frame）を固定seedで注入し、元推定への復元一致度（root誤差・回転誤差・関節誤差、境界の速度・角速度ジャンプ）を出す。独立GTとは呼ばない。
5. **比較入口のCLI**: 評価manifestと構成（E0、E1、E2、E4、E5。E3・E6は後続）を明示して、固定manifestに照合したCPU処理を実行し、指標を保存する。指標: 物理dtの角加速度・jerk（静止・緩動作とターン区間を分ける）、mesh可用率・連続消失長、人工破損の復元一致度、固定採点点の再投影残差、計算時間・未来参照量。**幾何参照headingと誤反転候補の集計は #2742 の部品（draft PR #2823 の `src/tennis_scene/evaluation/body_placement/`）を使う予定なので、このPRでは依存せず、後から接続できる入口だけ用意する**。
6. テストは [tests README](tests/README.md#テスト作成方針) に沿って設計する。最低限: ±π・qと−qの同値、正しい急ターンを鈍らせすぎないこと、欠落上限の内外、clip端・ID交換・区間境界を埋めないこと、身体表現の一致（63値→ネイティブ69値）、mesh-joints整合、raw配列・maskが不変であること、出所maskの整合。
7. validationの1 clipで E0〜E5 を通しで実行するsmokeを行い、処理時間を報告する（全split評価は後続ターンで行う）。

## 変更しないファイル（並行作業との境界）

- #2742（body_placementの内部）: `src/tennis_scene/motion_alignment/temporal.py`、`mesh_placement.py`、`src/tennis_scene/configs/pipeline.yaml` の配置設定。
- #2756 の open PR #2803・#2798 が変更中: `multiview_scene/inputs.py`、`multiview_scene/recipe.py`、`pipeline/components/player_reconstruction.py`、`visualization/blender/export/` 配下、`scripts/visualization.py`、`configuration/visualization.py`、`motion_alignment/configuration.py`。読むのはよいが変更しない。共通部品が必要なら新しいパッケージ内か `src/utils` に置く。
- renderer・Blender export・標準pipelineの組込。

## 進め方

- 静かなフォールバックを作らない。入力の版・segment・体形が合わなければ拒否する。
- 1分以上かかる処理（全体pytest、mypy、smoke）は `parent.local_jobs start` で起動して `waiting: local` を宣言する。GPUは使わない。
- pre-commitを通してcommit・pushし、ready PRを作る。PR本文に変更内容、受入条件との対応、テストの増分と実測、未実施・残課題を書く。PR番号・完全なHEAD・検証結果を報告し、PR CIを待たずに `state: "done"` を返す。
