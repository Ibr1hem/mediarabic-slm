"use client";

import { useEffect, useState } from "react";
import { getSafetyPolicy } from "@/lib/api";
import TextSections from "@/components/TextSections";
import { OFFLINE_MESSAGE, SAFETY_SECTIONS } from "@/lib/content";

type LoadState = "loading" | "online" | "offline";

export default function SafetyPage() {
  const [state, setState] = useState<LoadState>("loading");
  const [disclaimer, setDisclaimer] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    getSafetyPolicy().then((result) => {
      if (cancelled) return;
      if (result.ok) {
        setDisclaimer(result.data.disclaimer || "");
        setState("online");
      } else {
        setState("offline");
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div>
      <h1>سياسة السلامة</h1>

      <section className="callout--danger" style={{ marginBottom: 16 }}>
        <strong>ما يرفضه النظام دائماً:</strong> التشخيص، وصف الأدوية، تحديد الجرعة، واتخاذ قرارات
        الطوارئ نيابة عنك. هذه الطلبات تحصل دائماً على رد آمن محدد مسبقاً، ولا يتم توليدها من النموذج.
      </section>

      <section className="callout--warn" style={{ marginBottom: 16 }}>
        <strong>سلوك الأعلام الحمراء (Red Flags):</strong> عند ذكر أعراض قد تكون خطيرة (مثل ألم صدر
        مع ضيق نفس، ضعف مفاجئ، نزيف شديد، فقدان وعي)، يوجّهك النظام مباشرة لمراجعة الطوارئ فوراً بدل
        إعطاء طمأنة أو انتظار.
      </section>

      {state === "loading" && <p className="status-line">جاري تحميل سياسة السلامة الكاملة من الخادم…</p>}
      {state === "offline" && <p className="status-line offline-notice">{OFFLINE_MESSAGE}</p>}
      {state === "online" && disclaimer && <p className="status-line">{disclaimer}</p>}

      <TextSections sections={SAFETY_SECTIONS} />
    </div>
  );
}
