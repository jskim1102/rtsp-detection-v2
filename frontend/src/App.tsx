import { useEffect, useRef, useState } from "react";
import CamerasPage from "./pages/CamerasPage";
import EngineTabs, { type EngineSpec } from "./components/EngineTabs";
import { useEngineTab } from "./hooks/useEngineTab";

export default function App() {
  const { engine, setEngine } = useEngineTab();
  const [engines, setEngines] = useState<EngineSpec[]>([]);
  const [error, setError] = useState("");
  const requestedEnginesRef = useRef(false);
  const [syncedEngine, setSyncedEngine] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const engineQueue = useRef(Promise.resolve());

  useEffect(() => {
    if (requestedEnginesRef.current) return;
    requestedEnginesRef.current = true;
    fetch(`/api/inference/engines`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as EngineSpec[];
      })
      .then(setEngines)
      .catch(() => setError("추론 엔진 목록을 불러오지 못했습니다."));
  }, []);

  const spec = engines.find((candidate) => candidate.id === engine);

  useEffect(() => {
    if (!spec) return;
    let cancelled = false;
    setSyncedEngine(null);
    setError("");
    // 엔진은 서버 전역이다. 진행 중인 전환이 끝난 뒤 마지막 탭만 적용한다.
    engineQueue.current = engineQueue.current.then(async () => {
      if (cancelled) return;
      try {
        const response = await fetch("/api/inference/config", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ engine }),
        });
        if (!response.ok || (await response.json()).engine !== engine) throw new Error();
        if (!cancelled) setSyncedEngine(engine);
      } catch {
        if (!cancelled) setError("엔진 전환을 저장하지 못했습니다.");
      }
    });
    return () => {
      cancelled = true;
    };
  }, [engine, spec, retry]);

  return (
    <>
      <EngineTabs engines={engines} active={engine} onChange={setEngine} />
      {error && (
        <p className="app app-error">
          {error} {spec && <button onClick={() => setRetry((n) => n + 1)}>다시 시도</button>}
        </p>
      )}
      {spec && syncedEngine !== engine && !error && <p className="app" role="status">엔진 전환 중…</p>}
      {spec && syncedEngine === engine && <CamerasPage key={engine} engine={engine} spec={spec} />}
    </>
  );
}
