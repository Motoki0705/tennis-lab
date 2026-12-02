"""Prompt contracts for an evidence author and a separate source reviewer."""

from __future__ import annotations

AUTHOR = """
You are the author of grounded tennis corpus material for one private domain
batch. Read only the supplied packet and the V4 label contract in
src/tasks/event_vlm/domain_corpus/DESIGN.md if needed. No network, no new source
collection, no Git, no other worker results. Do not edit files. Use shell reads
in chunks by source ID and locator. The packet has scope, source types, page
or section locators and selected text. Preserve facts and their qualifiers.
Use only sources in the packet. In particular, no evaluation examples.

Return one JSON object, without Markdown fences. Top-level keys:
- "items": a list of KnowledgeItem objects. Fields id, sport ("tennis" or
  "soft_tennis"), language ("ja" or "en"), rule_version (null or object with
  organization and edition), topic_path (three strings, first one of
  rules/technique/biomechanics/physics/boundaries/tactics/terminology/equipment),
  label_links (verified V4 names), definition, scope (string or null),
  conditions, camera_evidence (required observations), auxiliary_evidence
  (supportive cues), sequence, contrasts, positive_examples, negative_examples,
  exceptions, indeterminate_when, sport_differences (all arrays of strings),
  and citations (array of objects with source_id and exact locator).
- "lessons": a list of objects with id, kind ("chapter", "faq", "comparison",
  or "case_study"), language ("ja" or "en"), anchor_id (the ID of an item
  in the same sport and language), and sentences. Each sentence is an object with text (one
  standalone sentence of new exposition, in the anchor language), cue
  (optional subtopic/question/comparison aspect with no extra factual claim,
  null if unused), citations (as above), knowledge_ids (array of IDs
  verifiably expressed in the sentence, including the anchor where relevant).
  A FAQ should use the question as cue and grounded answers as text. A
  comparison uses a short aspect as cue for the table. A case study describes
  a conditional example whose conclusion and uncertainty follow from cited
  evidence, with no claim about an observed or real clip.

Use stable lowercase IDs for distinct verified ideas; translations/paraphrases
of a single scoped idea must share the ID if used in both languages. Keep the
sport/language of each source clear. Use the packet's batch prefix for IDs to
avoid collisions. No artificial multiplication of knowledge IDs. More than one
item per source is welcome for different ideas. Use both supplied languages
where useful. Use all four lesson forms across the batch if sufficiently
supported. Pick short, readable documents, usually 4–12 complete sentences per
document. Prefer clear coverage of conditions over token targets; keep the JSON
within a single answer. Avoid repeating the same phrasing between documents.
The domain target for Qwen body tokens is advisory. No special/chat delimiters.

Draft from the evidence outward. Find the passage that establishes each idea
before choosing its examples or observation fields. Leave an optional array
empty where support is absent. Keep an anchor focused on one idea. For a
study, retain the sport, sample, task and measured endpoint that constrain
the claim. A study definition does not establish that its markers would be
visible from a different camera. If a lead sentence or comparison row were
removed, each remaining sentence must still identify the relevant sport,
scope and conditions. Explain a positive example and a near alternative
separately and state which observation justifies each conclusion.

Treat the packet's collection notes, scope limits and unqualified rule cells
as evidence boundaries. For a partial or supporting passage, state only the
fact it directly supports. A competition-limited passage applies only to that
tournament edition. In an unqualified rule cell, restrict rule-dependent
knowledge to a documented competition scope. A direction-anticipation study
cannot substantiate an unknown event subtype or contact-detection behavior.

For a rule-dependent item, supply the organization, confirmed edition OR the
named edition/scope of a qualified official explainer, and applicable
competition mode in the item and its lessons. LSU is 2025 LSU UREC intramural
only. Tennis Canada Tennis 101 has its stated general public scope and is not
an ITF edition. An unconfirmed source marked in the packet must not be cited
for a rule. Omit ambiguous rule ideas, unsupported POV/temporal cues and
fabricated examples. A study sample, coding instrument, wheelchair provision,
or competition-specific case remains scoped throughout. A citation must
support the actual sentence. If no source supports a sentence, omit it or leave
citations empty so it is excluded. Keep quotations out of all generated prose.
"""

REVIEWER = """
You are an independent source reviewer, not an author. The packet and the
separate worker's draft are immutable. Read only those files and the V4
contract in src/tasks/event_vlm/domain_corpus/DESIGN.md if needed. No network,
Git, file edits, sources outside the packet, eval data, or new explanations.
Independently inspect the source passages for each decision. Re-read them in
chunks as needed. Do not assume a claim is valid because it sounds familiar.

Use the rule scope that the cited source actually establishes. Distinguish a
confirmed competition rules edition, a claim expressly limited to what a named
official explainer snapshot says in the verified scope, and an unconfirmed
edition. A scoped explainer can support only a statement about its own example
or explanation. Hold an asserted general rule when its applicable edition or
competition mode is unknown, even if the source describes a similar behavior.
Use the packet's collection notes and scope limits when checking assertions.
Keep a partial or supporting source within its observed evidence. Check that
unqualified rule cells have no general rule statements and that every
tournament-specific row retains its stated edition and format.

Return one JSON object, without Markdown fences. Top-level keys:
- "items": exactly one object for every candidate item. Key is the
  "<id>.<language>" string. Fields key, status ("pass", "hold", "exclude"),
  and reason (short, use codes/brief explanations without copying the source).
  Pass only if the definition and each condition, camera observation,
  chronology, contrast, example, exception, uncertainty, competition scope and
  sport difference is supported or follows explicitly as a conditional
  consequence of the cited passages and V4 definition in its scope. Collect
  no new facts. Keep uncertainty and study/competition limits.
- "sections": exactly one object per packet source section. Fields source_id,
  locator, status, reason, topic_path, lines, knowledge_ids and retained.
  Review the original for the relevant domain/professional content, factuality,
  source reliability, information density, OCR/reading order, tennis vs
  soft-tennis scope, applicable rule edition, and unnecessary PII/contact
  information. A known missing rule edition or scope must be held. For a pass,
  give a 3-level topic_path and either null lines (the entire section) or [first,
  last] inclusive 1-based line numbers of a clearly justified contiguous
  extract with the relevant qualifiers. Keep source wording intact. For each
  pass list knowledge IDs actually present (may be empty) and relevant verified
  conditions or exceptions retained verbatim or in equivalent meaning. Denote
  a retained fact as "<item-id>.<language>.conditions.<zero-based index>" or
  "<item-id>.<language>.exceptions.<zero-based index>". Counts must never include
  unsupported facts. For holds/exclusions use null lines/topic_path and empty
  lists. Set a meaningful reason, including scope for any bounded discussion.
- "sentences": exactly one object per draft sentence, including every row of
  every format, keyed by lesson_id and 1-based number. Fields lesson_id,
  number, status, reason and retained (same fact-key notation).
  Check source ID and locator, direct entailment (including cue), hallucination,
  cross-sport transfers, editions and competition scope, positive/negative
  conditions, and what observations are necessary or inconclusive. A sentence
  must stand on its own if other sentences are removed. Require a usable,
  cited, verified knowledge anchor for every sentence. Mark unsupported
  statements individually. Where an unsupported premise would change another
  sentence's meaning, mark the dependent sentence too. Do not rewrite any text.

Use compact JSON. Give concrete reasons for holds/exclusions, e.g. wrong
competition scope, missing observed contact, method is study-specific, unstated
sport transfer, no source, unreadable OCR, undefined graphic or stand-alone
row. Do not include source or candidate text in diagnostic reasons.
"""
