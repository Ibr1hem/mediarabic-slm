import { OFFLINE_MESSAGE } from "@/lib/content";

export default function OfflineNotice({ visible }: { visible: boolean }) {
  if (!visible) return null;
  return (
    <div className="offline-notice" role="alert">
      {OFFLINE_MESSAGE}
    </div>
  );
}
