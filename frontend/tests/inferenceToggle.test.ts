import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const page = await readFile(new URL("../src/pages/CamerasPage.tsx", import.meta.url), "utf8");

test("추론 ON은 선택 모델을 함께 저장하고 서버 확인 후 검출 WS를 연다", () => {
  const toggle = page.slice(page.indexOf("const toggleInference ="), page.indexOf("const handleModelsChange ="));
  assert.match(toggle, /enabled: true, models/);
  assert.match(toggle, /if \(!r\.ok\) throw/);
  const ack = toggle.indexOf("await r.json()");
  assert.ok(ack > 0 && toggle.indexOf("setEnabled(") > ack);
  assert.match(page, /disabled=\{!hasModels \|\| toggling\[cam\.stream_key\]\}/);
});

test("설정 조회 실패를 서버에 미설정 상태로 다시 저장하지 않는다", () => {
  const load = page.slice(page.indexOf("async function fetchAll()"), page.indexOf("const normalized ="));
  assert.match(load, /if \(!r\.ok\) throw/);
  assert.match(load, /enabled: false, conf_threshold: null, models: \[\]/);
});

test("현재 엔진이 서버에서 확인돼야 카메라별 모델을 읽는다", async () => {
  const app = await readFile(new URL("../src/App.tsx", import.meta.url), "utf8");
  const confirmed = app.indexOf("(await response.json()).engine !== engine");
  assert.ok(confirmed > 0 && app.indexOf("setSyncedEngine(engine)") > confirmed);
  assert.match(app, /syncedEngine === engine && <CamerasPage/);
  assert.match(page, /spec\.presets\.includes\(name\)/);
});

test("모델 저장 실패 시 선택과 ON 상태를 앞서 바꾸지 않는다", () => {
  const save = page.slice(page.indexOf("const handleModelsChange ="), page.indexOf("const handleSettingsChange ="));
  const confirmed = save.indexOf("if (!sameModels(data.models, list)) throw");
  assert.ok(confirmed > 0 && save.indexOf("setModelsByCam(") > confirmed && save.indexOf("setEnabled(") > confirmed);
});
