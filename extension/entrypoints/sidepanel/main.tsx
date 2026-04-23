import { createRoot } from "react-dom/client";
import App from "./App.tsx";
import "./globals.css";

const root = document.getElementById("root");
if (!root) throw new Error("missing #root");

// No <StrictMode>: the side panel's useEffect opens a long-lived port that
// attaches chrome.debugger to the active tab. StrictMode's dev-mode double
// mount races two sessions onto the same tab, surfacing as "Another debugger
// is already attached". Background still serializes attach/detach per tab as
// a safety net for other reload/crash paths.
createRoot(root).render(<App />);
