"""Count independent contacts, training rows and the remaining class gaps."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from math import ceil
from typing import Any, get_args

from src.tasks.event_vlm.schema import Source, Split
from src.tasks.event_vlm.teacher.planning import MINORITY
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4

from . import TEACHER_VERSION, V4_VERSION, VERSION, WEB_VERSION
from .chat import Example

SPLITS: tuple[Split, ...] = get_args(Split)
SOURCES: tuple[Source, ...] = get_args(Source)
PLANNING_SUPPORT: dict[Split, int] = {"train": 30, "val": 20, "test": 20}


def summarize(
    examples: Mapping[Split, Sequence[Example]],
    cases: list[dict[str, Any]],
    teacher_report: dict[str, Any],
    web_report: dict[str, Any],
    web_manifest: dict[str, Any],
    partitions: dict[Split, Any],
    meiji_exclusions: dict[Split, dict[str, int]],
) -> dict[str, Any]:
    targets: dict[Split, dict[Source, Counter[str]]] = {}
    contacts: dict[Split, dict[str, Counter[str]]] = {}
    annotation_status: dict[Split, dict[str, Counter[str]]] = {}
    reasons: dict[Split, Counter[str]] = {}
    a2: Counter[str] = Counter()
    teacher_sources: Counter[str] = Counter()
    web_exclusions = {}
    clip_counts = {}
    for split in SPLITS:
        partition = partitions[split]
        web_clips = partition["web_clips"]
        clip_counts[split] = {
            "soft_tennis": len(partition["meiji_clips"]),
            "tennis": len(web_clips),
        }
        targets[split] = {source: Counter() for source in SOURCES}
        contacts[split] = {sport: Counter() for sport in ("soft_tennis", "tennis")}
        annotation_status[split] = {
            sport: Counter() for sport in ("soft_tennis", "tennis")
        }
        reasons[split] = Counter()
        web_exclusions[split] = {
            "excluded_contacts": sum(
                row["excluded_contacts"] for row in web_clips.values()
            ),
            "unlabelable_intervals": sum(
                row["unlabelable_intervals"] for row in web_clips.values()
            ),
            "clips_with_variable_pts": sum(
                row["variable_pts"] for row in web_clips.values()
            ),
            "unpublished_clips": Counter(
                item["reason"]
                for item in web_manifest["exclusions"]
                if item["split"] == split
            ),
        }
        for row in examples[split]:
            candidate = row.candidate
            target = row.label.subtype or row.label.status
            targets[split][candidate.source][target] += 1
            if row.unresolved_reason is not None:
                reasons[split][row.unresolved_reason] += 1
            if (
                candidate.source != "upstream_pred"
                and candidate.ground_truth is not None
            ):
                truth = candidate.ground_truth
                contacts[split][row.sport][truth.subtype] += 1
                annotation_status[split][row.sport][truth.annotation_status] += 1
            if row.teacher is not None:
                a2[target] += 1
                teacher_sources[candidate.source] += 1
    if sum(by_sport["soft_tennis"].total() for by_sport in contacts.values()) != 620:
        raise ValueError("V4 independent-contact inventory must contain 620 events")
    for split, by_sport in contacts.items():
        observed = {label: by_sport["tennis"][label] for label in EVENT_SUBTYPES_V4}
        if observed != web_report["class_by_split"][split]:
            raise ValueError(
                f"Web class counts disagree with the published report for {split}"
            )
    gaps: dict[Split, dict[str, dict[str, int | None]]] = {}
    for split, goal in PLANNING_SUPPORT.items():
        gaps[split] = {}
        for label in sorted(MINORITY):
            meiji = contacts[split]["soft_tennis"][label]
            web = contacts[split]["tennis"][label]
            gap = max(0, goal - meiji - web)
            gaps[split][label] = {
                "meiji": meiji,
                "web": web,
                "current": meiji + web,
                "additional_events": gap,
                "web_clips_at_observed_rate": (
                    0
                    if gap == 0
                    else ceil(gap * clip_counts[split]["tennis"] / web)
                    if web > 0
                    else None
                ),
            }
    adopted = a2.total()
    if adopted != teacher_report["label_conditioned"]["accepted_total"]:
        raise ValueError("Teacher counts disagree with the pilot report")
    teacher_exclusions: Counter[str] = Counter()
    for case in cases:
        if case["disposition"] != "excluded":
            continue
        if case["expected"]["exclusion"] is not None:
            reason = "candidate_ineligible"
        elif case["reaudit"] is not None:
            reason = (
                "unresolved_after_repair"
                if case["reaudit"]["verdict"] == "pass"
                else "failed_reaudit"
            )
        else:
            reason = "insufficient_evidence_in_adjudication"
        teacher_exclusions[reason] += 1
    if teacher_exclusions.total() != teacher_report["dispositions"]["excluded"]:
        raise ValueError("Teacher exclusions disagree with the pilot case ledger")
    return {
        "candidate_classes": targets,
        "independent_contacts": contacts,
        "annotation_status": annotation_status,
        "clip_counts": clip_counts,
        "unresolved_reasons": reasons,
        "v4_exclusions": meiji_exclusions,
        "web_exclusions": web_exclusions,
        "teacher": {
            "state": teacher_report["dispositions"],
            "by_class": a2,
            "by_source": teacher_sources,
            "exclusion_reasons": teacher_exclusions,
            "label_conditioned": teacher_report["label_conditioned"],
            "label_issues": [
                {
                    "candidate_id": row["candidate_id"],
                    "original_label": row["expected"]["subtype"],
                }
                for row in cases
                if row["disposition"] == "label_issue"
            ],
        },
        "cost": {
            "web": {
                key: web_report[key]
                for key in (
                    "attempt_count",
                    "attempts_with_usage",
                    "tokens",
                    "worker_wall_seconds",
                    "run_wall_seconds",
                    "billing_amount",
                )
            },
            "teacher_pilot": teacher_report["cost"],
        },
        "web_publication": {
            "stopped_at_utc": web_manifest["stopped_at_utc"],
            "clip_coverage": web_report["coverage"]["split"],
            "confirmed_clips": web_manifest["completed_clips"],
            "planned_clips": web_manifest["target_clips"],
        },
        "minority_planning_support": PLANNING_SUPPORT,
        "minority_gaps": gaps,
    }


def _table(columns: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ]


def data_card(stats: dict[str, Any]) -> str:
    teacher = stats["teacher"]
    conditioned = teacher["label_conditioned"]
    adopted = conditioned["accepted_total"]
    population = stats["candidate_classes"]
    train = sum(sum(population["train"][source].values()) for source in SOURCES)
    web = stats["web_publication"]
    web_cost, pilot_cost = stats["cost"]["web"], stats["cost"]["teacher_pilot"]
    pilot_observed = pilot_cost["observed"]
    exclusions = teacher["exclusion_reasons"]
    lines = [
        f"# {VERSION} データカード",
        "",
        f"train の A1 は {train:,} 候補、A2 は明治V4の監査済み {adopted} 候補です。",
        "A2 は同じ候補の A1 行を対照にできます。val/test は評価入力と参照ラベルを持ちます。",
        "Webの試合は元YouTube動画単位、明治V4は同一試合内のクリップ単位で分割されています。",
        "",
        "## 出典と利用条件",
        "",
        f"- 明治V4はソフトテニスのプロジェクト収録です。{V4_VERSION} の4視点・1080p短窓を照合して参照します。公開再配布ライセンスの記録は確認できませんでした。",
        f"- {WEB_VERSION} は硬式テニスです。{web['stopped_at_utc']} に注釈を停止し、{web['confirmed_clips']:,}/{web['planned_clips']:,} クリップを確定した部分版です。"
        " 固定720p JPEGから保存PTSで前2秒・後3秒の短窓を切り出しました。個々の出典とチャンネルはローカル manifest にあります。",
        "- Web映像はプロジェクトの決定に基づき、著作権法第30条の4の範囲での内部利用に限定し、再配布を禁止します。公開再配布の許諾は本版の利用根拠に含まれていません。"
        " [プロジェクトの決定](https://github.com/Motoki0705/tennis-lab/issues/2750#issuecomment-7330181366) ·"
        " [著作権法](https://laws.e-gov.go.jp/law/345AC0000000048#Mp-At_30_4)",
        "",
        "## クラス、候補源、split",
        "",
        "表は候補単位の学習ラベルまたは評価参照ラベルです。"
        " 同じ接触のoracle候補と上流候補を含みます。"
        " 上流の非接触はpilotで採用された1候補のみ確定しました。"
        " 曖昧な注釈、時刻ずれ、判定範囲外、除外接触の近傍、未確認のFPは unresolved で保持します。",
        "",
        *_table(
            (
                "クラス",
                *(f"{split}/{source}" for split in SPLITS for source in SOURCES),
            ),
            [
                (
                    label,
                    *(
                        population[split][source].get(label, 0)
                        for split in SPLITS
                        for source in SOURCES
                    ),
                )
                for label in (*EVENT_SUBTYPES_V4, "no_event", "unresolved")
            ],
        ),
        "",
        "## 競技と独立接触の支持数",
        "",
        *_table(
            (
                "split",
                "明治クリップ",
                "Webクリップ",
                "V4独立接触",
                "Web独立接触",
                "Web可変PTSクリップ",
            ),
            [
                (
                    split,
                    stats["clip_counts"][split]["soft_tennis"],
                    stats["clip_counts"][split]["tennis"],
                    sum(stats["independent_contacts"][split]["soft_tennis"].values()),
                    sum(stats["independent_contacts"][split]["tennis"].values()),
                    stats["web_exclusions"][split]["clips_with_variable_pts"],
                )
                for split in SPLITS
            ],
        ),
        "",
        "独立接触はV4のoracle注釈とWebの採用注釈から数えます。"
        " 上流候補の一致や採用教師の重複を加算せず、注釈の確度は statistics.json に残しました。",
        "",
        "### 少数クラスと追加収集の目安",
        "",
        "V4のみの支持数を起点にWebの増分を加え、計画上の目安を各クラス train 30・val 20・test 20 接触に置きました。"
        " この目安はサンプリングやモデル選定に使っていません。"
        " 追加クリップ数は、同じ Web の観測率を置いたときの「不足数 × 現在のクリップ数 / Web支持数」の切り上げです。"
        " Webで未観測のクラスは頻度推定に必要な観測がなく、同分布での外挿は未定です。"
        " 停止時のチャンネル偏りと競技差があるため、独立した試合を対象とする層化収集の下限目安として扱います。",
        "",
        *_table(
            (
                "クラス",
                "split",
                "V4",
                "Web増分",
                "合計",
                "不足接触",
                "追加Webクリップの試算",
            ),
            [
                (
                    label,
                    split,
                    row["meiji"],
                    row["web"],
                    row["current"],
                    row["additional_events"],
                    row["web_clips_at_observed_rate"]
                    if row["web_clips_at_observed_rate"] is not None
                    else "未観測",
                )
                for label in sorted(MINORITY)
                for split in SPLITS
                for row in (stats["minority_gaps"][split][label],)
            ],
        ),
        "",
        "## 推論教師",
        "",
        f"- {TEACHER_VERSION} のpilot 40候補のうち採用 {adopted}、除外 {teacher['state']['excluded']}、ラベル疑義 {teacher['state']['label_issue']}。"
        f" 採用内訳は陽性 {adopted - teacher['by_class'].get('no_event', 0)}、非接触 {teacher['by_class'].get('no_event', 0)} です。",
        f"- ラベル条件付きは採用 {conditioned['accepted']}/{adopted}（{conditioned['accepted_rate']:.1%}）。"
        " 明治V4のpilot共有入力に一致する監査済み本文をA2で使用します。Web、val、testの推論教師は0件です。",
        f"- 教師除外は候補の判定契約に不適格 {exclusions.get('candidate_ineligible', 0)}、"
        f" 裁定で映像根拠不足 {exclusions.get('insufficient_evidence_in_adjudication', 0)}、"
        f" 修復後に保留 {exclusions.get('unresolved_after_repair', 0)}、"
        f" 再監査不合格 {exclusions.get('failed_reaudit', 0)}。"
        " 裁定で映像根拠が足りなかった事例には再サーブが窓外だったサービスレットが含まれます。",
        *(
            f"- ラベル疑義 {item['candidate_id']} はV4の {item['original_label']} を保持し、"
            "ポイント終了境界に疑義ありと記録しました。"
            for item in teacher["label_issues"]
        ),
        f"- A2クラス内訳は {', '.join(f'{label} {count}' for label, count in sorted(teacher['by_class'].items()))} です。",
        "",
        "## 除外と保留",
        "",
        "V4のポイント外・レビュー除外、Webの除外接触・判定不能区間は元台帳を参照します。"
        " Webの未公開クリップには停止時に未着手、確定ラベルなし、工程失敗・保留の理由があります。"
        " A1の unresolved 理由別内訳は statistics.json にあります。",
        "",
        *_table(
            (
                "split",
                "V4 除外接触",
                "Web 除外接触",
                "Web 未着手",
                "Web 確定ラベルなし",
                "Web 工程失敗・保留",
            ),
            [
                (
                    split,
                    sum(
                        n
                        for key, n in stats["v4_exclusions"][split].items()
                        if key != "unlabelable_intervals"
                    ),
                    stats["web_exclusions"][split]["excluded_contacts"],
                    *(
                        stats["web_exclusions"][split]["unpublished_clips"].get(
                            reason, 0
                        )
                        for reason in (
                            "not_started_at_stop",
                            "no_final_labels_at_stop",
                            "stage_failed_or_held",
                        )
                    ),
                )
                for split in SPLITS
            ],
        ),
        "",
        "## 注釈・教師の生成費用",
        "",
        *_table(
            (
                "作業",
                "試行",
                "入力token",
                "キャッシュ入力",
                "出力token",
                "累積ワーカー時間 (h)",
            ),
            [
                (
                    "Web部分版",
                    web_cost["attempt_count"],
                    f"{web_cost['tokens']['input_tokens']:,}",
                    f"{web_cost['tokens']['cached_input_tokens']:,}",
                    f"{web_cost['tokens']['output_tokens']:,}",
                    f"{web_cost['worker_wall_seconds'] / 3600:.2f}",
                ),
                (
                    "V4教師pilot",
                    pilot_cost["attempts"],
                    f"{pilot_observed['input_tokens']:,}",
                    f"{pilot_observed['cached_input_tokens']:,}",
                    f"{pilot_observed['output_tokens']:,}",
                    f"{pilot_observed['elapsed_s'] / 3600:.2f}",
                ),
            ],
        ),
        "",
        "入力tokenはキャッシュ分を含みます。両作業とも1試行分のtokenが欠測しているため観測下限です。請求額は未取得です。"
        " [Web部分版の記録](https://github.com/Motoki0705/tennis-lab/pull/3201) ·"
        " [V4教師pilotの記録](https://github.com/Motoki0705/tennis-lab/pull/3247)",
        "",
    ]
    return "\n".join(lines)
