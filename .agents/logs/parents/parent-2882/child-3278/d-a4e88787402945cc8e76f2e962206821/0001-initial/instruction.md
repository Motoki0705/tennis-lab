# #3278（親 #2882）: multiview-v6 の公開版の品質監査を knowledge に記録する（記録専用 PR）

親 #2882 は multiview-v6 を公開し、公開版で品質監査と読み戻しを終えた。あなたの担当は子 Issue #3278 で、その結果を knowledge に記録する記録専用 PR を1本作ることだけ。#3278 の Acceptance checklist も読むこと。受入条件 (3) の「v5→v6 の品質差分、代表クリップの比較可視化、#2746 の独立4視点 GT と自動連結の照合が knowledge に記録されている」を満たす。

## 入力（読み取り専用）
- 公開版の監査出力ディレクトリ（メイン checkout の作業出力）: `[local path]`
  - `quality-audit/quality-audit.json`（254,674 バイト、SHA-256 `81e0a1949801b87d28f61c14f05dd3b4ba45793b8e8434aef9d0e58ed9967e54`）: 全体・split・クリップ別の集計、読み戻し、自動連結と GT の照合、比較動画の SHA-256
  - `quality-audit/comparison/*.mp4`: 比較動画4本（clip_013・clip_014・clip_049・clip_062）。repo には入れない。SHA-256 は監査 JSON にある。
  - `publish-verification.json`: 公開 commit、身体段の生成 commit、manifest・SHA256SUMS・監査の SHA-256、読み戻し結果
  - `publish-built.json`・`publish-verified.json`: 公開の1回目 `built`、2回目 `verified`
  - `auto-link.json`・`auto-adoption.json`: `match_default` の sidecar の SHA-256 と、採用した69本の追跡参照
  - `frozen-before.sha256`: 公開前に取った v4・v5 の manifest と SHA256SUMS の SHA-256（公開後に `sha256sum -c` で一致を確認済み）
  - `publish-v6.sh`: 親が実行した公開スクリプト（ローカルの絶対パスを含むので repo には入れない）
- 公開物: repo の `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6`（manifest の SHA-256 は `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955`）と `benchmarks/multiview-v6-identity/<同じSHA>[local path]`。**読むだけで、決して書き込まない。**
- 比較用の作業 store の監査（PR #3156 の検証時）: `[local path]`
  - 親が照合した結果、公開版と一致した。異なるのは次の5つだけ。
    - `manifest_sha256.v6`
    - `identity_linkage.links_sha256`
    - 比較動画3本（clip_013・clip_014・clip_049）の SHA-256
  - manifest と links が違うのは、結び付け先の manifest が違うため。
  - 動画が違う原因は確認していない。

## 公開の事実（親が確認済み）
- 公開 commit は main の `455ef5c0850ff2efe90a12d3ea98b304d4d88892`（PR #3156 のマージ commit）。
- 身体の各段は `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` で計算した成果物を再利用した。公開時に現在のコードから実行キーを再計算し、作業 store の `place.json` の記録と全69本で一致した。
- 構成: T2 追跡、配置プロファイル `s1-b0`（`player_reconstruction.placement.max_nfev` 800、向きの時間項は既定）、ボールは現行 C（v5 とバイト一致）、#2743 の補正なし（raw mask）、自動連結は `match_default`。
- 固定値:
  - manifest の SHA-256: `24d1c297…`
  - SHA256SUMS の SHA-256: `f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4`
  - 規模: 14,958項目を `sha256sum -c` で照合し、不一致0。manifest を含めて14,959ファイル、93,419,270,250 バイト。
  - 内容: 69クリップ、46,228フレーム、split は 47・11・11、イベント620件（不一致0）、ボール345配列。
- 読み戻し: `load_scene_result`・`MeijiBenchmark`・`Annotations.from_scene`・`load_player_identity_sidecars`・`HitterScene` で、それぞれ69本中69本が通った。
- 自動連結 `match_default` の `player_identity_links.json` の SHA-256 は `1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10`。

## やること
1. `knowledge-control` skill（`.agents/skills/knowledge-control/SKILL.md` と `references/record.md`、`knowledge/docs/format.md`、`knowledge/docs/artifacts-and-maintenance.md`）を読み、手動 run の手順で、task `tennis_scene` の run node を作る。
   - ID は既存の run ディレクトリ `knowledge/runs/run-i3113-meiji-v6-quality-audit/`（README・audit.py・render_comparison.py は main にある）に合わせるのが自然。既存の文書と衝突してツールが拒否したら、回避策を自作せずにツールの正規の選択肢を使う。それもなければ、止めて報告する。
   - `issue: 2882`、`date: '2026-12-02'`、`status: done`。
2. 証拠として、`quality-audit.json` と `publish-verification.json` を run ディレクトリへコピーする。
   - ファイルは256 KiB 以下、run の合計は2 MiB 以下に収める。
   - 動画は入れない。
3. node の内容:
   - **config**: 上の構成。
   - **metrics**: 次の値を、分母と一緒に入れる。
     - 4人実測率（全フレームと2D確認フレームの2通り）
     - 4人配置済みメッシュ率
     - メッシュ欠落率と最長欠落
     - 反転の代理指標
     - 再投影残差の p95
     - 位置差・向き差の p95 と最大
     - 自動連結の正解率と、ペアの適合率・再現率
     - GT の状態別件数
     - GT の ID が付かない配置行
     - 読み戻し件数
   - **repro**: commit は `455ef5c08…`。command は README の監査コマンドを repo 相対と変数で書き、絶対パスは入れない。
   - **artifacts**: run ディレクトリ、README、監査 JSON。比較動画は SHA-256 を記して repo 外に置く旨を書く。
   - **parents・relations**: 関連する既存 node を `kg_query.py` で探して結ぶ。候補は #2749 の追跡、#2746 のクリップ間 ID、v5 の帰属監査、ボール選択の比較、人物後段の比較。
4. 考察は日本語で書き、観測と仮説を分ける。少なくとも次を含める。
   - v5→v6 の改善: 4人実測 94.59%→99.24%（2D確認フレームでは 64.38%→95.98%）、配置済みメッシュ 90.74%→97.33%、欠落 2.45%→0.73%、最長欠落 1,007→62フレーム。非劣化として、反転の代理指標は0→0、再投影 p95 は 17.58→17.64 px。
   - 両版で有効な行の位置差は p95 で約3 µm、最大0.16 m だった。改善は主に、新たに実測・配置された行で生じている、という観測。
   - 自動連結は確定 GT の 271件中271件に一致し、ペアは 9,047件中9,047件。GT の mixed 2・unresolved 3 は別に記録した。
   - GT の ID が付かない配置行が1,970ある（clip_013 で466、clip_054 で751、clip_056 で751、clip_062 で2）。下流 #2748 はこの行を「ID 未解決」として選手別の分母から外す方針。
   - 限界:
     - 反転の指標は代理指標で、身体向きの独立したラベルはない。
     - 比較動画は4本だけ。
     - 動画のバイトが再描画で変わった（原因は未確認）。
5. `knowledge/summary.md` の「標準pipeline（tennis_scene）」節を node と照らし合わせ、`summary_impact` を決める。
   - multiview-v6 は #2748 の標準入力になる新しい公開版なので、`updated` が見込まれる。
   - その場合は既存の V4・V5 の行と重複しないように、短い1行で V6 の公開と主要指標を書き、node へリンクする。
   - 文字数の予算を守る。日付付きの追記はしない。
6. 必要なら `knowledge/runs/run-i3113-meiji-v6-quality-audit/README.md` から node や結果へリンクを張る。同じ数値を README と node の2か所に書かない。
7. knowledge の検査（record.md・format.md にある validate と CI 相当のコマンド）と pre-commit を通す。
8. 記録専用 PR を作る。
   - 本文は日本語。
   - `Closes #3278` と書き、ほかは `Refs #2882, #3156` とする（#2882 は閉じない）。
   - `## 実行証拠` 節には `json` のコードブロック1つだけを置く。
     - `head_sha`: 検証した HEAD の完全な SHA
     - `status`: `passed`
     - `command`: 監査コマンドを repo 相対と変数で書く
     - `exit_code`: 0
     - `result`: 公開版の監査 JSON の SHA-256、読み戻し69本中69本、主要指標
   - 補足は別の `##` 節に書く。
   - knowledge の検査結果も補足に書く。

## 守ること
- 共有 `.venv` で `uv sync` を絶対に実行しない。
- `data/` 配下と multiview-v4・v5・v6 には書き込まない。メイン checkout のファイルも変えない。
- 公開する文書（commit・PR・knowledge）に、ローカルの絶対パス、セッション ID、メールアドレスを書かない。
- 数値は入力 JSON から取る。推測で値・日付・Issue 番号を作らない。食い違いがあれば止めて報告する。
- 重い計算はしない。監査の再実行は不要。
- PR はマージしない（親が merge-knowledge で行う）。

## 最終報告
次の4点を報告する。
- PR の URL と HEAD の完全な SHA
- 変更したファイルの一覧（各サイズと run の合計）
- 考察の要約
- `summary_impact` の判断と根拠

knowledge の検査と pre-commit は、コマンドと結果も添える。
