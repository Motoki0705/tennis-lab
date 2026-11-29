---
title: コンフリクトが無ければ既存のPR CIでマージし、マージ後のmain CIは待たない
summary: PR CI成功後にmainが進んでも、コンフリクトが無ければmainを取り込まず既存の成功でマージする。コンフリクト時だけ修正後にCIをやり直し、マージ後のmain CIは待たない。
applies_to: all
source: 2026-11-29のユーザー指示（parent-sessionの自動マージにおけるCI待機の見直し）
created: &id001 2026-11-29
last_verified: *id001
evidence: review progressionのCI待機・競合修正・マージ後確認の実装と、ops/review READMEのCI待機の説明を照合する。
citations:
- path: .agents/ops/review/progression.py
  note: CI待機・修正・マージ後確認の段階
- path: .agents/ops/review/README.md
  note: 自動マージの仕様
---

ユーザーは、PRのマージでCIを待つ時間を短くすることを優先している。PRの現HEADでCIが成功していれば、その後に `main` が進んでも、コンフリクトが無い限り `main` を取り込まず、CIもやり直さずにマージする。CIが通った時点の `main` と現在の `main` の差による意味的な衝突は、マージ後の `main` で見つかってよいと判断している。

コンフリクトがある場合だけ、修正してからCIをやり直す。コンフリクトのためにPRのCIが起動しない場合も、CIのタイムアウトを待たずに修正へ進む。マージ後は `main` のCIを待たずに完了とし、`main` の失敗はマージ後の監視で扱う。記録専用PRも同じ方針にそろえる。

**使い方:** マージの自動化やparent-sessionの手順を変えるときは、`main` への追従やマージ後のCI待機を前提にしない。待機を増やす変更は、この判断と照らして人間に確認する。
