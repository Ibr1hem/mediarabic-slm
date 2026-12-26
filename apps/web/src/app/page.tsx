import Link from "next/link";
import Disclaimer from "@/components/Disclaimer";
import { PROJECT_NAME, PROJECT_SUBTITLE } from "@/lib/content";

export default function HomePage() {
  return (
    <div>
      <section className="hero">
        <h1 className="hero__title">{PROJECT_NAME}</h1>
        <p className="hero__subtitle">{PROJECT_SUBTITLE}</p>
        <Link href="/ask" className="button">
          ابدأ السؤال
        </Link>
      </section>

      <Disclaimer />

      <section className="card" style={{ marginTop: 24 }}>
        <h2 className="section-title" style={{ marginTop: 0 }}>
         عن هذا النموذج       
        </h2>
        <p>
          هذا نموذج محلي يهدف إلى شرح المصطلحات الطبية، وتبسيط تعليمات الطبيب، وتوجيه المستخدم
          نحو الاختصاص المناسب، وكشف أعراض الخطر دون تشخيص أو وصف علاج أو تحديد جرعة أو اتخاذ قرار
          طوارئ نيابة عنك.
        </p>
        <p>
          <Link href="/about">اقرأ المزيد عن كيفية عمل النظام</Link> أو{" "}
          <Link href="/safety">اطّلع على سياسة السلامة الكاملة</Link>.
        </p>
      </section>
    </div>
  );
}
