import Link from "next/link";

export default function PoliciesLayout({ children }: LayoutProps<"/">) {
  return (
    <main className="mx-auto min-h-svh max-w-2xl px-5 py-10 sm:px-10 sm:py-16">
      <Link href="/" className="text-sm text-white/55 underline underline-offset-4 hover:text-white/90">
        ← Tennis Lab
      </Link>
      <article className="mt-8 space-y-5 text-sm leading-relaxed text-white/75 [&_h1]:text-2xl [&_h1]:font-medium [&_h1]:text-white/95 [&_h2]:mt-7 [&_h2]:font-medium [&_h2]:text-white/90 [&_a]:underline [&_a]:underline-offset-4">
        {children}
      </article>
    </main>
  );
}
