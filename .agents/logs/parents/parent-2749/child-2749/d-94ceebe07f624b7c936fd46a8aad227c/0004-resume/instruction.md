## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
失敗情報を調べ、自分で直せるか親AIの判断が必要かを決める。
直せる場合は実装・意味のある検証・pre-commit・commit・pushを行い、その直後にターンを終了する。
CIの待機は呼出側CLIが担当する。workerはpush後にCIを待たない。
親の判断が必要ならoutcomeをneeds_parentにし、parent_requestへ具体的な依頼を書く。
最終報告は次のschemaを満たすJSONオブジェクト1つだけにする。
repairedのparent_requestはnull、needs_parentでは非空文字列を必須にする。
head_shaは報告時の完全な40桁commit。verificationには実施した検証と結果・未実施を記す。
修正の識別情報は {"schema_version": 1, "repair_id": "parent-2749-b5d205507e4f41389e8c9f477c47b6d2", "pr": 2846}
報告schemaは {"type": "object", "additionalProperties": false, "required": ["schema_version", "repair_id", "pr", "outcome", "head_sha", "summary", "verification", "parent_request"], "properties": {"schema_version": {"type": "integer", "const": 1}, "repair_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"}, "pr": {"type": "integer", "minimum": 1}, "outcome": {"enum": ["repaired", "needs_parent"]}, "head_sha": {"type": "string", "pattern": "^[a-f0-9]{40}$", "maxLength": 40}, "summary": {"type": "string", "pattern": "[local path]"}, "verification": {"type": "array", "items": {"type": "string", "pattern": "[local path]"}}, "parent_request": {"type": ["string", "null"], "pattern": "[local path]"}}}

# PR #2846 正式レビュー round 1（major 3件）修正指示

正式レビュー（run `parent-2749-b5d205507e4f41389e8c9f477c47b6d2`、対象 HEAD `ebac09bae930a0b9997771b327b09ad608b8ec95`）で、以下の **major 3件** が指摘されました。3件すべて妥当であり、必ずすべて修正・検証・回帰テスト追加して PR #2846 へ push してください。

---

## Major 1: 共通支持視点がない別人を重複と判定し、選手枠を失う（`reassignment.py:132`）

### 指摘原文
> 実行検証。4台の合成カメラで、0.40 m 離れた別々の選手をそれぞれ異なる2台で正確に観測させました。相手の骨格への正規化再投影残差は、各候補の支持2台で約0.004と0.25でした。`reassignment.py:132` は方向ごとに最小値を取るため、閾値0.10を超える支持視点が両方向にあっても、`_duplicates` は全3時刻を `duplicate` と判定しました。この判定は全枠の排他制約になり、両候補が固定核の場合は `anchor_conflict` でクリップ全体の選手割当が保留されます。矛盾する有効な支持観測がある場合は仮説を未確定に留め、既存の近接別人テストに支持カメラ集合が互いに素なケースを追加してください。

### 修正要件
1. `src/tennis_scene/multiview_tracking/reassignment.py` の重複仮説判定を見直し、方向ごとに `min` を取って矛盾する支持視点を握りつぶす挙動を修正すること。有効な支持観測の中に閾値を超える矛盾した再投影残差がある場合は `duplicate`（確信ある重複・排他制約）にせず、未確定（`ambiguous` 等）または非重複に留めること。
2. 既存の近接別人テスト（`tests/unit/tennis_scene/multiview_tracking/`）に、**4台カメラ・0.40 m 離れた別々の選手を互いに素な 2 台ずつで観測し、相手骨格への正規化再投影残差が片側カメラで小さく他方カメラで >0.10 になるケース**を追加し、`duplicate` 判定・`anchor_conflict` にならないことを検証すること。
3. **実データ整合確認（必須）**: この修正を入れた上で、`clip_014`・dev 4本・test 4本（および全 69 本）の T2 結果（割当・出力 SHA・指標）が変わるかを確認すること。
   - もし実データ結果が完全一致する場合はその確認事実（出力 digest 一致）を最終報告に明記すること。
   - もし 1 件でも実データ結果が変わる場合は、dev/test/69 本の集計・`knowledge/runs/run-i2749-multiview-tracking-ablation/`・`knowledge/nodes/tennis_scene/000111-...`・`knowledge/summary.md` および必要なら該当クリップの GVHMR 検証も新結果に合わせて整合更新すること（`kg_validate.py --base-ref origin/main --check-summary` と `kg_repro_paths.py` も再確認）。

---

## Major 2: 追跡の変更だけで標準パイプラインの既存キャッシュが失効する（`compatible_source_digests` / PR #2822）

### 指摘原文
> 実行検証。固定 main と PR を統合したソース一覧をメモリ上で作り、リポジトリの `compatible_source_digests` を標準レシピの設定で適用しました。有効な差は `multiview_tracking` の9ファイルだけですが、標準レシピの `code_sha256` は `6e47d0aa…` から `fbadfa66…` へ変わりました。互換表は移動済みの `tennis_scene/pipeline/source_identity.py` と #2822 より前の `inventory.py` のハッシュを要求するため、実ファイル一覧には適用されません。標準パイプラインはこの値をコンポーネントの実行キーに含めるため、既存の推論成果物がキャッシュミスになります。`test_fp32_cache_compatibility.py:293` は履歴上のハッシュを補った一覧を使うため、この回帰を検出できません。現行のソース一覧で標準側の識別子を維持し、追跡側では新方式を識別できることを検証してください。

### 修正要件
1. まず最新の `origin/main`（#2822 を含む）をブランチへマージし、現行リポジトリの実ファイル一覧上で `compatible_source_digests` が実際にどのように適用されるかを確認すること。
2. `multiview_tracking_cache_compatibility.json`（および関連する互換解決ロジック）を現行 `main` の実ファイル構成・ハッシュに正しく適合させ、**標準レシピの `code_sha256` が現行のソース一覧上で不必要に変化せず既存コンポーネントキャッシュを維持する**こと、かつ **追跡（`multiview_tracking`）側では新方式（T2）と旧方式を確実に識別できる**ことを両立させること。
3. 履歴ハッシュを補った擬似一覧ではなく、**現行リポジトリの実ファイル一覧そのもの**を使って、標準レシピの `code_sha256` 維持と追跡側の識別変化を検証する回帰テストを追加すること。

---

## Major 3: 未確定の連結 margin が読戻し後に曖昧さなしとして扱われる（`slot_assignment.py:274`, `tracking.py:342`, `evaluate.py:145,245`）

### 指摘原文
> 静的な推論。主問題に時間切れの暫定解がある場合や、主解が最適でも辺を除いた比較解の最適性を証明できない場合、`slot_assignment.py:274` は連結 margin を `None` にします。記述子には未確定と残りますが、`tracking.py:342` は新規連結の行とその補間行に `temporal_margin=-1`、`id_ambiguous=False` を出します。README の配列契約では `-1` は比較対象なしで、`read_tracks` が返す配列からは未確定を区別できません。実際に `evaluate.py:145,245` はこの連結の実測行を曖昧さなしの precision–coverage に算入し、Scene にも `id_ambiguous=False` が渡ります。未確定状態を読戻しと採点まで伝え、主解が最適で比較解だけが時間切れになるケースを既存のソルバテストと保存・読戻しテストで守ってください。

### 修正要件
1. `slot_assignment.py` で連結 margin が未確定（`objective_margin is None`、主問題が時間切れ暫定解、または主解は最適だが辺除外の比較解が時間切れ／最適性未証明）となった場合、`tracking.py` で該当する新規連結の到着実測行および隙間補間行に `id_ambiguous=True` を確実に立て（かつ `temporal_margin` と記述子・README の契約を矛盾なく明示し、`read_tracks` の読戻し結果から未確定リンクが曖昧さなしと誤認されないようにする）、`knowledge/runs/run-i2749-multiview-tracking-ablation/evaluate.py` の曖昧除外 precision–coverage 計算および Scene 受け渡しでも「曖昧さなし」として混入しないようにすること。
2. `src/tennis_scene/multiview_tracking/README.md` の `temporal_margin` / `id_ambiguous` および記述子契約の説明を整合させること。
3. 既存のソルバテスト（`test_slot_assignment.py`）と保存・読戻しテスト（`test_tracking.py`）および `evaluate.py` 関連の確認に、以下を明示的に追加して検証すること：
   - **主解が `optimal` で、辺を除いた比較解だけが時間切れ（最適性未証明）になるケース**
   - **主解自体が時間切れ暫定解（`time_limit_feasible`）になるケース**
   - 上記いずれも `read_tracks()` 読戻し後に `id_ambiguous=True`（曖昧さなしとして扱われないこと）と記述子側の未確定状態が一致して伝搬すること。

---

## 検証・引き渡し条件
- 変更後、ローカルで関連 `pytest`（`tests/unit/tennis_scene/multiview_tracking/`, `tests/unit/tennis_scene/test_multiview_pose_store.py`, `test_fp32_cache_compatibility.py` 等）、`ruff`、`mypy`、`kg_validate.py --base-ref origin/main --check-summary`、`kg_repro_paths.py` をすべて終了コード 0 で通過させること。
- 修正コミットを `codex/parent-2749-issue-2749-primary`（PR #2846）へ push し、CI 完了は待たずに親へ引き渡すこと。
- 完了報告には、新 HEAD 完全 SHA、各 major 3 件の具体的な修正内容、追加した回帰テスト名と結果、Major 1 修正後の実データ（`clip_014`[local path]`code_sha256` 確認結果を明記すること。
