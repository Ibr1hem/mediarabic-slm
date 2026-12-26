import Link from "next/link";
import { PROJECT_NAME } from "@/lib/content";

const LINKS = [
  { href: "/", label: "الرئيسية" },
  { href: "/ask", label: "اسأل" },
  { href: "/safety", label: "السلامة" },
  { href: "/model-card", label: "بطاقة النموذج" },
  { href: "/about", label: "حول المشروع" },
];

export default function NavBar() {
  return (
    <header className="nav">
      <div className="nav__inner">
        <Link href="/" className="nav__brand">
          {PROJECT_NAME}
        </Link>
        <nav className="nav__links" aria-label="التنقل الرئيسي">
          {LINKS.map((link) => (
            <Link key={link.href} href={link.href} className="nav__link">
              {link.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
