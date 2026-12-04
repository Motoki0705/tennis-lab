#3474 の実装と val 64件の比較を完了しました。実装 PR とナレッジ記録 PR はともに ready で、各 HEAD の CI が通過しました。[実装 PR #3477](https://github.com/Motoki0705/tennis-lab/pull/3477) · [ナレッジ記録 PR #3496](https://github.com/Motoki0705/tennis-lab/pull/3496)

実装 HEAD は `81d10af716db1dfbcdce83185a507ea939d96f89` です。評価と SFT のプロンプト token の一致を固定 tokenizer で確認しました。M1 は Transformers 5.24.1 と Outlines 1.3.3、M2〜M4 は vLLM 0.34.0 と XGrammar 0.2.8 の `qwen3_coder` を使用しました。5つの tool 条件すべてで64件が単一の `submit_contact` を返し、`parse_error` と打ち切りは0件でした。

| 条件 | 書式完了 自由 → tool | 大分類 accuracy / macro-F1（%） | 詳細分類 accuracy / macro-F1（%） |
|---|---:|---:|---:|
| M1 非思考 | 53 → 64 | 3.23 / 3.92 → 0 / 0 | 3.23 / 2.35 → 0 / 0 |
| M2 非思考 | 0 → 64 | 0 / 0 → 12.90 / 11.85 | 0 / 0 → 6.45 / 6.96 |
| M3 非思考 | 64 → 64 | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 |
| M4 非思考 | 0 → 64 | 0 / 0 → 30.65 / 20.11 | 0 / 0 → 16.13 / 18.33 |
| M4 思考 | 22 → 64 | 11.29 / 11.72 → 27.42 / 17.59 | 4.84 / 6.41 → 14.52 / 12.72 |

質問明確化での書式完了は M2 が0件、M4 が21件でした。形式エラーの内訳は M1 自由生成の `wrong_keys_or_types` 11件と、M2 自由・明確化の `invalid_json` 各64件、M4 非思考の自由64件・明確化43件、M4 思考の自由42件です。M3 の tool は62件が `invalid_label` でした。

M4 思考は `qwen3` で `<[local path]>` の直後から制約を適用しました。`xhigh`、生成上限65,536、seed 0、MTP無効です。壁時計は自由生成3,051.60秒、tool call 1,410.94秒で、ピーク VRAM は77,957 MiBと80,501 MiBでした。自由生成は同時8件・バッチ上限16,384、tool call は同時24件・8,192です。

12条件の再採点が保存済み指標と一致し、7組の候補別比較 JSON も Drive 保存版とバイト単位で一致しました。由来別の表、クラス別の誤り、速度、各実行 HEAD、生出力と指標の SHA-256 を記録しました。[#3474 の結果](https://github.com/Motoki0705/tennis-lab/issues/3474#issuecomment-7407335597) · [比較表と照合結果](https://github.com/Motoki0705/tennis-lab/blob/5619096eecdb2658750b446d6e843d0a6b64c731/knowledge/nodes/event_vlm/000029-group-i3474-submit-contact-val64.md)

A100 の新規実行は、スモークと失敗試行を含めて preflight 開始から終端まで計1時間15分28秒でした。Codex セッションは集計時点で75,085,118 token、うち73,956,608 token がキャッシュ済み入力です。API サーバーとの速度の直接比較と val 全件評価は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}