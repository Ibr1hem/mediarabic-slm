import { DISCLAIMER_TEXT } from "@/lib/content";

export default function Disclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <div className={compact ? "disclaimer disclaimer--compact" : "disclaimer"} role="note">
      {DISCLAIMER_TEXT}
    </div>
  );
}
