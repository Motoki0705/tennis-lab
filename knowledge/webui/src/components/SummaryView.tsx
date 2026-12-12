"use client";

import { useEffect, useRef, useState } from "react";
import type { SummaryHeading } from "@/lib/types";
import { Icon } from "./Icon";
import { Html } from "./Html";

/** The research summary with a contents list that follows the reading position. */
export function SummaryView({ html, toc }: { html: string; toc: SummaryHeading[] }) {
  const scroller = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(toc[0]?.id ?? "");

  useEffect(() => {
    const root = scroller.current;
    if (!root || !toc.length) return;
    const headings = toc
      .map((h) => root.querySelector<HTMLElement>(`#${CSS.escape(h.id)}`))
      .filter((el): el is HTMLElement => el !== null);
    // The active section is the last heading above the upper third of the view.
    function update() {
      const limit = (root!.getBoundingClientRect().top || 0) + root!.clientHeight / 3;
      let current = headings[0]?.id ?? "";
      for (const el of headings) if (el.getBoundingClientRect().top <= limit) current = el.id;
      setActive(current);
    }
    update();
    const target: HTMLElement | Window = root.scrollHeight > root.clientHeight ? root : window;
    target.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      target.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [toc, html]);

  function jump(event: React.MouseEvent<HTMLAnchorElement>, id: string) {
    const heading = scroller.current?.querySelector<HTMLElement>(`#${CSS.escape(id)}`);
    if (!heading) return;
    event.preventDefault();
    heading.setAttribute("tabindex", "-1");
    heading.scrollIntoView({ block: "start" });
    heading.focus({ preventScroll: true });
    setActive(id);
  }

  return (
    <div className="summary-view" ref={scroller}>
      <div className="summary-layout">
        {toc.length > 0 && (
          <nav className="summary-toc" aria-label="目次">
            <p className="summary-toc__title">
              <Icon name="list" />
              目次
            </p>
            <ol>
              {toc.map((h) => (
                <li key={h.id} data-level={h.level}>
                  <a
                    href={`#${h.id}`}
                    aria-current={active === h.id ? "location" : undefined}
                    onClick={(event) => jump(event, h.id)}
                  >
                    {h.text}
                  </a>
                </li>
              ))}
            </ol>
          </nav>
        )}
        <Html as="article" className="summary-document prose" html={html} />
      </div>
    </div>
  );
}
