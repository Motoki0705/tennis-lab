# PR #3156 正式レビュー round 1 の major 5件への対処

正式レビュー（run `parent-2882-ec6bdaee81e74916bf01b4474345492b`、HEAD `d42bd0b7634b`）で major 5件が出た。親は5件とも採用する。指摘の原文と、親の判断・方針を下に書く。

## major 1: 凍結入力を照合した後に別の実体を処理できる

**指摘（原文）**

静的な推論。`inputs.py` は v5 の index と `clip.json` を照合した後、同じパスを開き直して JSON を読みます。上流成果物も `scene_index.py` が記述子をハッシュ後に開き直し、`codec.py` が配列をハッシュ後にパスから mmap します。HMR2 は `run_phase` の入力照合ループが全件終わってから映像パスを開き、保存する SHA-256 は `ClipSource` から転記します。同じ寸法・フレーム数の映像に入れ替わると、別のフレームから計算した特徴に元の SHA-256 が付く経路が残ります。イベント再生も注釈スキーマを固定値で先に照合した後、`annotation_assets` でパスからハッシュを取り直し、公開側はスキーマの固定値を比較しません。照合済みのバイト列や固定したスナップショットを処理へ渡し、照合直後に入力が切り替わる回帰ケースを追加してください。 [固定入力の読込](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/inputs.py#L322) [実行計画](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/reconstruction.py#L597) [イベント再生](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/release.py#L699)

## major 2: 公開時に身体キャッシュと確定した main の実装が照合されない

**指摘（原文）**

保存済み成果物の読み取り検証と静的な推論。`build_release` は `body-build.json` と配置プロファイルを照合しますが、身体実装の digest は receipt に書かれた値をそのまま照合基準にします。身体実装が変わった checkout でも、古い receipt と成果物が互いに整合すれば公開できます。さらに `body_source_files` は、選手行を組み立てる `_bind_players` や CPU 配置を構成する `_cpu_placement` を含む `meiji_v6/` 全体を除外するため、`place` をやり直してもその変更をキーで検出できません。実際の作業版では manifest の `code_commit` は CPU 配置の `72a0f95`、公開版の組立記録は `d42bd0b7` で、manifest からは組立時の commit を識別できません。計算に効くビルダー実装を段階別のキーに含め、公開時に確定 checkout と照合した上で、再利用元と組立の commit を記録してください。 [実装キー](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/reconstruction.py#L132) [公開時の照合](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/release.py#L568)

## major 3: 自動連結の採用時に match_default の全設定と追跡一式の digest を確認しない

**指摘（原文）**

静的な推論。`publish_auto_sidecars` は #3139 の `validate_published_auto_links` を呼び、全クリップの追跡 artifact ID・記述子 SHA-256 と GT ファイル SHA-256 を公開 manifest に照合します。一方、プリセットの設定は encoder・regime・update_mode の3項目だけを見ます。`row_margin` や別の初期化方式で生成したリンクも、入力記録の preset 名が `match_default` なら採用できます。また、入力記録と Auto リンクの `tracking_sha256` は相互に照合されますが、GT 文書の追跡一式の `tracking_sha256` との等値は検査しません。既定プリセットの完全な設定と GT の追跡一式の digest を照合し、同じクリップ参照で設定または一式の digest だけが違うケースを拒否してください。 [自動連結の公開処理](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/src/tennis_scene/meiji_v6/identity.py#L263) [既存の GT・Auto 照合](https://github.com/Motoki0705/tennis-lab/blob/367e42a15e9f370f2c24c9755774e2f8eda03b6d/src/tennis_scene/player_identity/tracking_evaluation.py#L117)

## major 4: 公開後監査に4人実測率・身体反転率・自動連結の GT 照合がない

**指摘（原文）**

保存済み監査 JSON の読み取り検証と静的な推論。`audit.py` は4人のメッシュ配置率を集計しますが、T2 の `PoseTracks` は選択 ID の照合にだけ使うため、親が求める v5→v6 の4人実測率を算出しません。両版の yaw の差は出しますが、身体反転率を測る基準や欠落率の集計もありません。また、公開 manifest に結び付いた Auto サイドカーを受け取らないため、独立4視点 GT に対する連結精度と `mixed_track`・`unresolved` の監査ができません。#2749 の実測集計と #3139 の GT 照合を再利用し、公開版を入力に各指標の分母と有効条件を確認できる手順にしてください。 [監査の集計](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/knowledge/runs/run-i3113-meiji-v6-quality-audit/audit.py#L209) [親の完了条件](https://github.com/Motoki0705/tennis-lab/issues/2882)

## major 5: 比較動画の矢印が配置済みの身体の正面を示さない

**指摘（原文）**

数値例の実行検証と静的な推論。`render_comparison.py` は `player_yaw` を `(sin(yaw), cos(yaw))` に変えて矢印を描きます。`player_yaw` は身体の横軸から得た角度で、身体の正面を得るにはレンダラーの補償回転も必要です。既存の `renderer_rotation` と `physical_heading_rad` に yaw と補償回転がともにゼロの直立姿勢を入れると、正面はコートの −Y、監査の矢印は +Y になりました。4視点と上面図の両方で、身体が反転したかの目視判断を誤らせます。既存の身体正面の復号と有効条件を描画に使ってください。 [比較動画の描画](https://github.com/Motoki0705/tennis-lab/blob/d42bd0b7634bdc69e9df0c31649b47c9901d2aac/knowledge/runs/run-i3113-meiji-v6-quality-audit/render_comparison.py#L69) [身体正面の定義](https://github.com/Motoki0705/tennis-lab/blob/367e42a15e9f370f2c24c9755774e2f8eda03b6d/src/tennis_scene/evaluation/body_placement/heading.py#L136)

## 親の判断と方針

### major 1（照合後の別実体）
- `meiji_v6` 内で照合後にパスを開き直している箇所（v5 の index・`clip.json`、イベント注釈）は、照合したバイト列をそのまま解析に渡す。公開側でも注釈スキーマの固定値を比較する。
- 共有モジュール（`pipeline` の `scene_index.py`・`codec.py`）は、同じハンドルまたは同じ mmap のバッファでハッシュと読込を行う形に直してよい。共有部品なので、既存の利用元が壊れないことをテストで確かめる。出力のバイトは変わらないはず。
- 映像は全体をスナップショットに複製しない。段階の処理の直前と直後の両方で固定 SHA-256 を照合し、どちらかが違えば成果物を記録せずに止める。直前・直後の照合の間に入れ替わって元に戻る場合は検出できないことを、README に残る制約として書く。
- 照合直後に入力が入れ替わる回帰ケースを、上の各経路について追加する。

### major 2（身体キャッシュと確定した main の実装）
- 段階ごとの実行キーに、その段の計算に効くビルダー実装（`meiji_v6` の該当関数を含む）を入れる。GPU 段（代表視点・HMR2・GVHMR）のキーに配置・組立だけの実装を混ぜない。
- 公開時は、実行中の checkout から各段のキーを計算し直し、再利用する成果物のキーと照合する。違えばその段から再計算を求めて止める（receipt の値を照合基準にしない）。
- manifest に、段ごとの再利用元の commit と、組立の commit を記録する。
- キーの変更で GPU 段の再計算が必要になる場合は、training queue で全69クリップを再計算してよい（約30分）。CPU 配置の再実行（約82分）も同様。必要になったかどうかと実測時間を報告する。

### major 3（自動連結の採用時の確認）
- `match_default` の完全な設定（プリセットの全項目）を、コードの既定プリセットと照合する。
- 入力記録・Auto リンクの `tracking_sha256` が、GT 文書の追跡一式の `tracking_sha256` と等しいことを照合する。
- 同じクリップ参照で、設定または追跡一式の digest だけが違うケースを拒否するテストを追加する。照合部品が #3139 側（`player_identity`）に置くのが自然なら、そちらに置いてよい。

### major 4（公開後監査の指標）
#2882 の完了条件の比較表（4人実測率・4人配置済みメッシュ率・身体反転・欠落率・ボール外れ値・連続性・クリップ間 ID 連結精度と #2746 由来の GT 照合・`clip_062` 等の要注意クリップ監査）をすべて出せるようにする。
- **4人実測率**: #2749 の実測集計（`knowledge/runs/run-i2749-multiview-tracking-ablation/`）の定義を再利用し、v5（v4 追跡）と v6（T2）を同じ定義で比べる。分母（全時刻、2D で4人を確認した時刻）を併記する。
- **身体反転率**: 独立した向きラベルはないので、精度ではなく代理指標として定義する。既存の `physical_heading_rad`（`evaluation/body_placement/heading.py`）で身体正面を復号し、有効条件を満たす連続フレーム間で正面が閾値（例: 120°）を超えて変わった割合を数える。閾値・分母・有効条件を出力と README に明記する。v5 と v6 を同じ定義で比べる。
- **欠落率**: 選手ごとの配置の欠落（有効 mask が偽）の割合と、欠落区間の長さの分布。
- **ボール**: 配列が v5 とバイト一致することを確かめ、外れ値・連続性は「v5 と同一」と記録する（再計算は不要）。
- **自動連結の GT 照合**: 公開 manifest に結び付いた Auto サイドカーを入力にとり、#3139 の GT 照合（`tracking_evaluation`）を再利用して、確定 GT に対する連結精度と `mixed_track`・`unresolved` の監査を出す。
- 各指標の分母と有効条件を出力 JSON に含める。

### major 5（比較動画の矢印）
- 既存の身体正面の復号（`physical_heading_rad` と補償回転）と有効条件を使って矢印を描く。有効でないフレームには矢印を描かない。
- 直立・yaw 0・補償回転 0 の姿勢で、矢印がコートの −Y（既存定義の正面）を向くことを確かめるテストを追加する。

## 進め方
1. 5件を実装し、各件の回帰テストを足す。
2. 実行キーを照合し、必要な段だけを再計算する（GPU は training queue 経由）。全69クリップを作業 store に組み立て、再実行で `verified` を確かめる。
3. 監査スクリプトを作業 store の `release/` で通し、出力に全指標と分母があることを確かめる（結果の数値は PR に載せない。公開後に親が公開先で実行する）。
4. pre-commit・関連テスト・push 前の規約テストを通して push し、PR #3156 の本文（新 HEAD・manifest の SHA-256・各 major への対処）と #3113 のコメントを更新する。各 major の修正 commit・テスト名・検証結果を報告して `state: "done"` を返す。正式レビューの続行は親が行う。
