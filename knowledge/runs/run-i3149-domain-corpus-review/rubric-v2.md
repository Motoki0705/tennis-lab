# Independent corpus audit rubric v2

Use the five mandatory gates, source inventory, and eight axes in the pinned DESIGN.md and original audit instructions. The rules below specify the rare-cell axis and the evidence to record for applicability. Keep the evidence standard for the other axes and the mandatory gates. These instructions apply equally to admitted, held, and excluded claims.

## Rare-cell contribution

First identify the sport and cell of the principal claim, including any substantive contrast, using the case body, cited primary material, and the cell definitions in DESIGN.md. A label link is a hint. The case must actually teach the knowledge or contrast in that sport. A word shared with another sport or cell does not establish a relationship. For example, a research paper using “accuracy” need not contribute to the `unknown` cell.

Use the same CELL_REFERENCE.json when scoring the original release and a revision. It records the 34 cell requirements and the source-link floors in `curated-3146-v2-r1`. A target cell is a cell whose source-link floor was unmet in N or M in that reference. The original collection status explains whether the shortfall includes edition uncertainty. The reference marks opportunities for comparison. A floor marked met records linked output sources, while evidence for the full content and coverage requirements still needs review. Apply the full requirements to each release's coverage separately.

| Value | Decision |
| --- | --- |
| `not_applicable` | The evidence suffices to determine that the principal claim and its substantive contrasts do not address any target cell. For example, an ordinary overhead serve explanation with no underhand or rally contrast is outside the target cells. |
| `unverified` | A relevant case, sport, edition, locator, or source section is missing or ambiguous, and the available evidence cannot establish applicability or distinguish the contribution levels. Explain which evidence is needed. |
| `0` | The claim substantively addresses a target cell, but available evidence shows that its explanation is empty, inapplicable, or erroneous for that cell. For example, classifying all low contacts as serves omits point initiation and reverses the distinction from a low rally stroke. |
| `1` | A cited source supports a useful observation, definition, or contrast for a target cell, but an important condition or distinction is missing. For example, a low upward swing is described with a source, while the contact-before-ground condition of a match serve is omitted. |
| `2` | The claim provides a traceable, source-supported, usable contribution for a target cell, with the decisive scope, sequence, or contrast it needs. For example, a rule explanation distinguishes low match serves from low rally strokes and bounced practice feeds by ball origin, point initiation, and contact before the ball reaches the ground. |

When a case makes several equally central claims about target cells, consider each and record what limits the rating. Use 0 for a demonstrated material error in one of these claims, otherwise use `unverified` if missing evidence prevents assessment, or the lowest supported numerical grade across these claims. An individual grade of 2 records a contribution by that claim. Cell fulfillment still requires the full coverage conditions, official scope where required, and the independent-source floor. Determine each gate from its own evidence.

## Reasons for applicability

In addition to the existing vote fields, include `score_reasons`, a JSON object keyed by axis ID. Always include `rare_cell_contribution`. For a target cell, name its sport and cell, and cite the source ID and locator used or identify the missing evidence. For `not_applicable`, state why the case's subject is outside the target cells. For every other axis scored `not_applicable` or `unverified`, identify the inapplicable task or the evidence needed. Keep these reasons short and refer to the evidence without quoting primary material.
