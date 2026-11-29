{
  "schema_version": 1,
  "repair_id": "parent-2749-b5d205507e4f41389e8c9f477c47b6d2",
  "pr": 2846,
  "outcome": "repaired",
  "head_sha": "b0861189909fdef6ec50eba42a94926972f13d8b",
  "summary": "正式レビューのmajor 3件を修正し、既存PR #2846のブランチへpushしました。重複判定は方向ごとに有効な全支持視点の最大再投影残差を使い、矛盾する視点があれば未確定にします。標準レシピのキャッシュは取り込んだmainの実ファイル構成に合わせて互換性を維持しました。主解または辺除外後の比較解が未証明の新規連結は、到着実測行と隙間の補間行に temporal_margin=-1 と id_ambiguous=true を保存します。記述子の objective_margin=null と ambiguous=true も一致します。",
  "verification": [
    "固定multiview-v5の全69本をT2で再生しました。7候補対が重複から未確定に変わり、選手割当と全PoseTracks配列のSHA-256は69本すべてで一致しました。4枠実測は45,878/46,228時刻で一致しました。",
    "clip_014の診断7/7、dev 4本の1,919/2,246、凍結test 4本の2,676/2,986で正しい4人の実測数が一致しました。IDF1、HOTA、曖昧除外のprecision–coverageを含む全採点値も一致しました。記述子SHA-256は実装digestと来歴の更新により69本で変わりました。修正前後のdigestはknowledge/runs/run-i2749-multiview-tracking-ablation/reassignment_review.jsonに保存しました。同ファイルのSHA-256はd88024b8a8e6f91e0ecac2c46e0bff1c942b7755e94024f872a9094298d957e6です。clip_014は公開CLIでも全配列が一致しました。",
    "main b95d65239c30ae59095beec4a574b3fac6617890を取り込み、実ファイル1,868件で標準レシピのcode_sha256を照合しました。Torch・TensorRTとも変更前後でd4fee5b1654e1d81e7ea1604b65568ae7cdbdbb70c5c73608f026b7079ece876に一致しました。追跡の旧方式とT2は同一入力・設定でもexecution keyとartifact IDが異なりました。",
    "回帰テストはtest_close_people_with_disjoint_support_keep_both_fixed_cores、test_live_tracking_reassignment_preserves_standard_recipe_code_sha256の2条件、test_optimal_primary_keeps_margin_unknown_when_edge_exclusion_times_out、test_unproven_join_ambiguity_survives_readback_scoring_and_sceneの主解・比較解の時間切れ2条件が通過しました。既存のtest_tracking_cli_pins_candidates_and_preserves_their_source_timelineも拡張し、通過しました。",
    "関連pytestは101件成功、150.03秒、終了コード0。ruff、mypy、pre-commit、kg_validate.py --base-ref origin/main --check-summary、kg_repro_paths.pyもすべて終了コード0でした。knowledgeは796ノードでエラー・警告0、490本のrepro.shと633参照に欠損・検証不能0でした。",
    "追跡配列が一致したためGVHMRは再実行していません。この修正ターンではtennis_scene全体のpytest再実行とpush後のCI完了確認は未実施です。"
  ],
  "parent_request": null
}