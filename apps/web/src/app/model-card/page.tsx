"use client";

import { Fragment, useEffect, useState } from "react";
import { getModelCard } from "@/lib/api";
import TextSections from "@/components/TextSections";
import { MODEL_CARD_SECTIONS, OFFLINE_MESSAGE } from "@/lib/content";
import type { ModelCardResponse } from "@/lib/api";

type LoadState = "loading" | "online" | "offline";

export default function ModelCardPage() {
  const [state, setState] = useState<LoadState>("loading");
  const [runtimeConfig, setRuntimeConfig] = useState<ModelCardResponse["runtime_config"]>(null);

  useEffect(() => {
    let cancelled = false;
    getModelCard().then((result) => {
      if (cancelled) return;
      if (result.ok) {
        setRuntimeConfig(result.data.runtime_config ?? null);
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
      <h1>بطاقة النموذج</h1>

      {state === "loading" && <p className="status-line">جاري تحميل بطاقة النموذج من الخادم…</p>}
      {state === "offline" && <p className="status-line offline-notice">{OFFLINE_MESSAGE}</p>}

      {state === "online" && runtimeConfig && (
        <section className="card" style={{ marginBottom: 16 }}>
          <h2 className="section-title" style={{ marginTop: 0 }}>
            إعدادات التشغيل الحالية
          </h2>
          <dl className="debug-panel__list">
            {Object.entries(runtimeConfig).map(([key, value]) => (
              <Fragment key={key}>
                <dt>{key}</dt>
                <dd>{String(value)}</dd>
              </Fragment>
            ))}
          </dl>
        </section>
      )}

      <TextSections sections={MODEL_CARD_SECTIONS} />
    </div>
  );
}
