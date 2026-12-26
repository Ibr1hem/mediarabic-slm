import type { Metadata } from "next";
import NavBar from "@/components/NavBar";
import "./globals.css";

export const metadata: Metadata = {
  title: "MediArabic SLM",
  description: "مساعد تثقيف صحي عربي.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ar" dir="rtl">
      <body>
        <NavBar />
        <main className="page">{children}</main>
        <footer className="footer">
          MediArabic SLM — نموذج جامعي تجريبي، للتثقيف الصحي فقط.
        </footer>
      </body>
    </html>
  );
}
