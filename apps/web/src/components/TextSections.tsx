import type { TextSection } from "@/lib/content";

export default function TextSections({ sections }: { sections: TextSection[] }) {
  return (
    <article className="card">
      {sections.map((section) => (
        <section key={section.title}>
          <h2 className="section-title">{section.title}</h2>
          <ul>
            {section.items.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </section>
      ))}
    </article>
  );
}
