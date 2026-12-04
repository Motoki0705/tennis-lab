# ポイント終了原因の参照 v2

2026-12-05 に人間が37点を確認した。28点は初版と同意し、9点で原因を変更した。採点用 v2 では8点の修正を反映し、clip_006 は台帳との食い違いが解決するまで不明とした。未確認の32点は v1 の値と `ai_draft` を引き継ぐ。点の順序、勝者、V4 と得点台帳の入力ハッシュは v1 と一致する。 [人間の確認と親の判断](https://github.com/Motoki0705/tennis-lab/issues/3491#全体方針合意事項)

| 点 | v1 | v2 |
| --- | --- | --- |
| clip_011、clip_039、clip_052 | `unknown` | `net_error` |
| clip_019、clip_035、clip_067 | `unknown` | `other/failed_to_clear_no_net` |
| clip_028 | `out_wide` | `out_long` |
| clip_041 | `out_wide` | `double_fault` |
| clip_006 | `unknown` | `unknown`。`review_conflict` に人間の確認と台帳の勝者を保存 |

- clip_028 は確認画面が原因の変更で終端を空にした。人間から判断を委ねられた親が、e020 の後の唯一の着地 e021 を補った。V4 のフレーム1178を `terminal_frame` に使い、クリップ内秒を fps から得た。信頼度は `high`、由来は `human_corrected`。
- clip_006 は人間が `unreturned/rally_untouched` と −Y 側の e015 を選んだ。C1 の規則では −Y が得点側になり、台帳の B（＋Y）と食い違う。C1 の語彙に従い `human_reviewed` を使い、`review_conflict` に確認値と見直し待ちの状態を残した。これを除いた全試合の M3 参照は68点。
- clip_041 は e001 と e011 を1本目・2本目のフォルトとし、それぞれ再試行番号0、物理原因は不明とした。C1 のダブルフォルト検証が第2サーブを決め手に求めるため e011 を指定した。終端イベント・フレーム・秒は `null`。検証では e011 より後を点の外として扱った。勝者は A（−Y）。
- clip_035 で人間が選んだ e042 は、V4 に採用外の打球として記録されている。C1 に従って v2 の参照上の決め手として保持した。V4 の採用フラグと推定入力は固定版のものを使う。

## 入出力

| ファイル | SHA-256 |
| --- | --- |
| `terminal_cause_gt.v1.json` | `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` |
| `review_v2/terminal_cause_gt.review.v2.json` | `8e9fd0c67f5ce92e0a12d58b97bb4fb37a35eca5979da2099bccf78df681b06e` |
| [`review_targets.json`](review_targets.json.md) | `cc0dd4ea44568a7e149be7de6a4b3033408b2c80c2cb33b7f86ff6676d0b1a49` |
| [`make_review_v2.py`](make_review_v2.py.md) | `d81cc25b434b96ae83aebaf2a93283e8b2d4e3faf5aab6461f8706d8548fb2a7` |
| [`review_v2.html`](review_v2.html.md) | `96a1ad2d95eec1159862c1036b204d97bd9b836d42f70b28cae6960555ffdad1` |
| [`build_reference.py`](build_reference.py.md) | `f38f4ebb1390e3bfbf171a6f3385fe7547f998ca8a76bfad831f57ab64588755` |
| `terminal_cause_gt.v2.json` | `897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654` |

参照と人間の確認結果は `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/` に置く。v2 は v1 と同じ点ラベルの書式に `version: 2` と確認の出典を加える。

## 再現

リポジトリのルートから実行する。研究記録に収録した4ファイルを元のバイト列に復元する。確認画面の生成と参照の検証に C1 の `39353aec192b49430e4a88a6f1f92f7d2808bb1f` を使った。現在の `v4_reader` では C1 が使う `_validate_coverage` が削除されているため、この版の `src` と C1 の生成モジュールを展開する。

```bash
project_root="$PWD"
ref_records="$project_root/knowledge/research/match-sequence-confirmation/reference-v2"
data_root="$(realpath data)"
c1_root="$(mktemp -d)"
ref_scripts="$c1_root/reference-v2"
mkdir "$ref_scripts"
.venv/bin/python - "$ref_records" "$ref_scripts" <<'PY'
import sys
from pathlib import Path

records, output = map(Path, sys.argv[1:])
for name in ("build_reference.py", "make_review_v2.py", "review_v2.html", "review_targets.json"):
    record = (records / f"{name}.md").read_bytes()
    source = record.split(b"````", 1)[1].split(b"\n", 1)[1]
    payload, ending, remainder = source.rpartition(b"\n````\n")
    if not ending or remainder:
        raise ValueError(f"Invalid source record for {name}")
    (output / name).write_bytes(payload)
PY
git archive 39353aec192b49430e4a88a6f1f92f7d2808bb1f \
  src knowledge/runs/run-i2753-terminal-cause-gt | tar -x -C "$c1_root"
export PYTHONPATH="$c1_root:$c1_root/knowledge/runs/run-i2753-terminal-cause-gt"
cd "$c1_root"
"$project_root/.venv/bin/python" -B "$ref_scripts/build_reference.py" \
  --data-root "$data_root" --targets "$ref_scripts/review_targets.json" \
  --review "$data_root/tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v2/terminal_cause_gt.review.v2.json"
```

生成時に3つの入力ハッシュと参照先の V4・得点台帳を照合し、全69点に C1 の検証を適用する。同じバイト列が既に公開先にある場合は照合する。確認画面を再生成するには、同じ環境で `"$project_root/.venv/bin/python" -B "$ref_scripts/make_review_v2.py" --data-root "$data_root" --targets "$ref_scripts/review_targets.json"` を使う。
