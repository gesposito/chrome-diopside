import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";

type PermissionState = "asking" | "granted" | "denied" | "error";

function PermissionPage() {
  const [state, setState] = useState<PermissionState>("asking");
  const [errorMsg, setErrorMsg] = useState<string>("");

  useEffect(() => {
    // Calling `getUserMedia` here — a full extension tab — surfaces the
    // browser's native mic permission prompt. Once granted, the permission
    // sticks to the extension's origin and the side panel / offscreen docs
    // can call `getUserMedia` again without re-prompting. The popup /
    // side-panel contexts can't trigger the prompt themselves, which is
    // why we bounce through this full-tab page on first run.
    const run = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        stream.getTracks().forEach((t) => t.stop());
        setState("granted");
        // Auto-close after a beat so the user can read the success message.
        setTimeout(() => window.close(), 1500);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (err instanceof DOMException && err.name === "NotAllowedError") {
          setState("denied");
        } else {
          setState("error");
        }
        setErrorMsg(msg);
      }
    };
    void run();
  }, []);

  return (
    <div style={{ font: "14px system-ui", padding: 32, maxWidth: 520 }}>
      <h1 style={{ margin: "0 0 16px" }}>Chrome Diopside</h1>
      <p style={{ color: "#555", margin: "0 0 24px" }}>
        Microphone access is used only to transcribe speech locally in the side panel. Audio never
        leaves your machine.
      </p>
      {state === "asking" && (
        <div>
          Waiting for permission… if no prompt appears, click the 🎤 icon in the address bar.
        </div>
      )}
      {state === "granted" && (
        <div style={{ color: "#0a7c3b" }}>✓ Microphone access granted. You can close this tab.</div>
      )}
      {state === "denied" && (
        <div style={{ color: "#b91c1c" }}>
          ✗ Permission denied. Re-open this page from the extension icon or allow the site via the
          address-bar 🎤 menu, then refresh.
        </div>
      )}
      {state === "error" && (
        <div style={{ color: "#b91c1c" }}>
          Unexpected error: <code>{errorMsg}</code>. Check that a microphone is connected and no
          other app is holding it.
        </div>
      )}
    </div>
  );
}

const root = document.getElementById("root");
if (!root) throw new Error("missing #root");
createRoot(root).render(<PermissionPage />);
