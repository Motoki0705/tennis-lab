/**
 * Plain-text excerpt of a Markdown note for list previews. Links keep their
 * text, images keep their alt text, and strong, strike, code and block marks
 * are dropped. Single `*` and `_` stay, since identifiers such as
 * `ball_detection` use them. Whitespace collapses, and text longer than `max`
 * characters ends with an ellipsis. The note itself is shown in full elsewhere.
 */
export function markdownExcerpt(markdown: string, max = 140): string {
  const text = markdown
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/<[^>]+>/g, " ")
    .replace(/^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)/gm, "")
    .replace(/(\*\*|__|~~|`)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  const chars = Array.from(text);
  return chars.length > max ? `${chars.slice(0, max).join("").trimEnd()}…` : text;
}
