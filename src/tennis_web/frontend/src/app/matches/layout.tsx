import { authRequired } from "@/lib/data/settings";

export default function MatchesLayout({ children }: LayoutProps<"/matches">) {
  return authRequired() ? <div className="contents" data-protected-match>{children}</div> : children;
}
