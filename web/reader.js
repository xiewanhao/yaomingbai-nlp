"use strict";

const el = id => document.getElementById(id);
const names = {
  DOSE: "剂量", FREQ: "频次", ROUTE: "给药途径", DURATION: "疗程",
  INDICATION: "适应症状", SPECIAL: "特殊人群", CONTRA: "说明书禁忌", RESTRICTION: "用药限制", NOTE: "注意事项"
};
const summaryFields = [
  ["DOSE", "用量"], ["FREQ", "用药频次"], ["ROUTE", "给药途径"], ["DURATION", "疗程"]
];
const mobile = matchMedia("(max-width: 680px)");
function primaryInput() {
  const cameraFirst = mobile.matches;
  const first = el(cameraFirst ? "camera" : "upload");
  const group = first.parentElement;
  if (group.firstElementChild !== first) group.prepend(first);
  el("camera").classList.toggle("primary", cameraFirst);
  el("upload").classList.toggle("primary", !cameraFirst);
}
primaryInput();
mobile.addEventListener("change", primaryInput);
el("help").onclick = () => el("guide").showModal();
let result = null;
let stream = null;
let cameraRequest = 0;
let photoURL = "";
let transcription = null;
let selectedLanguage = "auto";
let busy = false;

function say(message) {
  el("status").textContent = message;
}

function progress(step) {
  const steps = [...el("progress").children];
  const index = steps.findIndex(item => item.dataset.step === step);
  el("progress").hidden = index < 0;
  steps.forEach((item, i) => {
    item.classList.toggle("done", i < index);
    item.classList.toggle("current", i === index);
  });
}

async function run(action) {
  if (busy) return;
  busy = true;
  el("status").classList.add("working");
  const controls = document.querySelectorAll("#home button, #work button, #recover button, #viewfinder button, #language");
  const previous = [...controls].map(control => control.disabled);
  controls.forEach(control => { control.disabled = true; });
  el("source").readOnly = true;
  try {
    await action();
  } catch (error) {
    say(error.message || "操作失败，请重试。");
  } finally {
    controls.forEach((control, i) => { control.disabled = previous[i]; });
    el("source").readOnly = false;
    el("status").classList.remove("working");
    progress(null);
    busy = false;
  }
}

async function api(path, body, type) {
  let response;
  try {
    response = await fetch("/api/" + path, {method: "POST", headers: {"Content-Type": type, ...patientHeaders()}, body});
  } catch {
    throw new Error("暂时连不上识别服务，请检查网络后重试。");
  }
  const data = await response.json().catch(() => ({}));
  if (response.status === 401) lockPatient();
  if (!response.ok) throw new Error(data.error || "识别失败，请重试。");
  return data;
}

function releaseCamera() {
  ++cameraRequest;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  el("video").srcObject = null;
  el("viewfinder").hidden = true;
}

function setPhoto(blob) {
  if (photoURL) URL.revokeObjectURL(photoURL);
  photoURL = blob ? URL.createObjectURL(blob) : "";
  el("thumb").hidden = !blob;
  transcription = null;
  el("imageReview").hidden = !blob;
  for (const id of ["mini", "reviewPhoto"]) {
    if (blob) el(id).src = photoURL;
    else el(id).removeAttribute("src");
  }
  el("large").removeAttribute("src");
}

function home() {
  el("saveMedicine").hidden = true;
  releaseCamera();
  setPhoto(null);
  result = null;
  selectedLanguage = "auto";
  el("language").value = "auto";
  el("source").value = "";
  el("home").hidden = false;
  el("work").hidden = el("recover").hidden = el("results").hidden = true;
  el("engine").hidden = el("copy").hidden = true;
  countChars();
  say("");
}

function countChars() {
  const length = Array.from(el("source").value).length;
  el("charCount").textContent = length.toLocaleString("zh-CN") + " / 12,000";
  el("charCount").classList.toggle("over", length > 12000);
}

function showEditor() {
  el("saveMedicine").hidden = true;
  el("workTitle").textContent = result ? "校对说明书" : "输入说明书";
  el("home").hidden = el("recover").hidden = true;
  el("work").hidden = false;
  el("editor").hidden = false;
  el("results").hidden = el("review").hidden = el("toggleSource").hidden = true;
  el("cancelEdit").hidden = !result;
  el("go").textContent = result ? "重新提取" : "提取信息";
  el("copy").hidden = el("engine").hidden = true;
  countChars();
  say("");
  el("source").focus();
}

function showSource(open) {
  el("review").hidden = !open;
  el("toggleSource").hidden = !mobile.matches;
  el("toggleSource").textContent = open ? "收起原文" : "展开原文";
  el("toggleSource").setAttribute("aria-expanded", String(open));
}

function renderEvidence(active = null) {
  const chars = Array.from(result.text);
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  for (const item of result.points) {
    // Context cues can overlap another entity. Give the selected span priority.
    if (item.start < cursor || (active && item !== active &&
        item.start < active.end && active.start < item.end)) continue;
    fragment.append(chars.slice(cursor, item.start).join(""));
    const word = document.createElement(item === active ? "mark" : "span");
    word.className = "entity-word";
    word.dataset.type = item.label;
    word.title = names[item.label];
    word.textContent = chars.slice(item.start, item.end).join("");
    fragment.append(word);
    cursor = item.end;
  }
  fragment.append(chars.slice(cursor).join(""));
  el("evidence").replaceChildren(fragment);
}

function chipText(item) {
  return item.table_unit && !item.text.endsWith(item.table_unit) ? item.text + item.table_unit : item.text;
}

function locate(item) {
  renderEvidence(item);
  for (const other of el("results").querySelectorAll("button[aria-pressed]")) {
    other.setAttribute("aria-pressed", String(other.entity === item));
  }
  showSource(true);
  showPhotoLines(item);
  el("evidence").querySelector("mark")?.scrollIntoView({block: "nearest"});
}

function showPhotoLines(item) {
  const boxes = el("lineBoxes");
  boxes.replaceChildren();
  el("zoomBoxes").replaceChildren();
  if (!transcription) return;
  if (result.text !== transcription.text) {
    el("photoNote").textContent = "原文已修改，可对照照片核查。";
    return;
  }
  const selected = item ? transcription.lines.filter(line => line.start < item.end && item.start < line.end) : [];
  for (const line of selected) {
    const [left, top, right, bottom] = line.box;
    const frame = document.createElement("i");
    frame.style.left = left * 100 + "%";
    frame.style.top = top * 100 + "%";
    frame.style.width = (right - left) * 100 + "%";
    frame.style.height = (bottom - top) * 100 + "%";
    el("zoomBoxes").append(frame.cloneNode());
    boxes.append(frame);
  }
  el("photoNote").textContent = selected.length ? "原图定位 · " + item.text : "点击提取词条，在原图上定位所在行。";
}

function showResults(data) {
  el("saveMedicine").hidden = false;
  result = data;
  const points = data.points ?? data.entities.filter(item => summaryFields.some(([key]) => key === item.label));
  result.points = points;
  el("workTitle").textContent = "原文核对";
  el("work").hidden = el("results").hidden = false;
  el("home").hidden = el("recover").hidden = el("editor").hidden = true;
  el("count").textContent = (data.language === "zh" ? "中文" : "英文") + " · " + points.length + " 项";
  el("engine").textContent = data.engine || "";
  el("engine").hidden = !data.engine;
  el("copy").hidden = !points.length;
  renderSummary(data.text, points);
  renderLegend(points);
  renderEvidence();
  showPhotoLines(null);
  const groups = el("groups");
  groups.replaceChildren();
  for (const [label, title] of Object.entries(names)) {
    if (summaryFields.some(([key]) => key === label)) continue;
    const found = points.filter(entity => entity.label === label);
    if (!found.length) continue;
    const row = document.createElement("div");
    const heading = document.createElement("h3");
    const list = document.createElement("ul");
    row.className = "row";
    row.dataset.type = label;
    heading.textContent = title;
    for (const item of found) {
      const button = document.createElement("button");
      button.className = "point";
      button.textContent = statementText(item, data.language);
      const reviewText = transcription?.text === data.text && transcription.lines.some(
        line => line.review_text && line.start < item.end && item.start < line.end);
      if ((item.section && item.section !== title) || reviewText || item.label === "CONTRA") {
        const source = document.createElement("small");
        source.className = "source-label";
        source.textContent = [item.section && ("原文 · " + item.section), reviewText && "识字有差异，请核对原图"].filter(Boolean).join("　");
        button.append(source);
      }
      button.entity = item;
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => locate(item);
      const entry = document.createElement("li");
      entry.append(button);
      list.append(entry);
    }
    row.append(heading, list);
    groups.append(row);
  }
  el("tip").textContent = points.length ? "点击词条可定位到原文。" : "这段文字中未提取到目标信息，可展开原文核对。";
  showSource(!mobile.matches);
  say("");
  el("resultTitle").focus({preventScroll: true});
}

function statementText(item, language) {
  return item.text.replace(/\s*\n\s*/gu, language === "en" ? " " : "").trim();
}

function doseContext(chars, item) {
  const left = chars.slice(Math.max(0, item.start - 26), item.start).join("");
  const prefix = left.split(/[。；;，,：:\n【】]/u).pop();
  return (prefix || "") + chipText(item);
}

function renderSummary(text, entities) {
  const summary = el("summary");
  const chars = Array.from(text);
  summary.replaceChildren();
  summary.hidden = !entities.some(item => summaryFields.some(([label]) => item.label === label));
  for (const [label, title] of summaryFields) {
    const found = entities.filter(item => item.label === label);
    const cell = document.createElement("div");
    cell.dataset.type = label;
    const term = document.createElement("dt");
    term.textContent = title;
    const value = document.createElement("dd");
    cell.append(term, value);
    if (!found.length) {
      value.className = "empty";
      value.textContent = "未提取到";
    }
    for (const item of found) {
      const button = document.createElement("button");
      button.entity = item;
      button.textContent = label === "DOSE" ? doseContext(chars, item) : chipText(item);
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", title + "：" + button.textContent + "，定位到原文");
      button.onclick = () => locate(item);
      value.append(button);
    }
    summary.append(cell);
  }
}

function renderLegend(entities) {
  const legend = el("legend");
  legend.replaceChildren();
  for (const [label, title] of Object.entries(names)) {
    if (!entities.some(item => item.label === label)) continue;
    const key = document.createElement("li");
    key.dataset.type = label;
    key.textContent = title;
    legend.append(key);
  }
}

async function copyResults() {
  const lines = ["药明白 · 说明书提取结果"];
  const chars = Array.from(result.text);
  for (const [label, title] of Object.entries(names)) {
    const found = result.points.filter(item => item.label === label)
      .map(item => label === "DOSE" ? doseContext(chars, item) : summaryFields.some(([key]) => key === label)
        ? chipText(item) : statementText(item, result.language) + (item.section ? "（" + item.section + "）" : ""));
    if (found.length) lines.push("", title, ...[...new Set(found)].map(text => "• " + text));
  }
  lines.push("", "原文：", result.text, "", "以上为文字抽取结果，不构成用药建议。");
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
  } catch {
    const field = document.createElement("textarea");
    field.value = lines.join("\n");
    el("results").append(field);
    field.select();
    if (document.execCommand("copy")) {
      field.remove();
      say("已复制分点结果。");
    } else {
      say("请长按选中的分点结果，选择复制。");
      field.addEventListener("blur", () => field.remove(), {once: true});
    }
    return;
  }
  const button = el("copy");
  button.classList.add("copied");
  button.lastElementChild.textContent = "已复制";
  clearTimeout(copyResults.timer);
  copyResults.timer = setTimeout(() => {
    button.classList.remove("copied");
    button.lastElementChild.textContent = "复制结果";
  }, 1800);
}

async function extract() {
  const text = el("source").value;
  if (!text.trim() || Array.from(text).length > 12000) {
    showEditor();
    say("请输入 1 至 12000 字的说明书原文。");
    return;
  }
  progress("extract");
  say("正在提取用药信息…");
  const language = el("language").value;
  const source = transcription ? "photo" : "text";
  const lines = transcription?.text === text ? transcription.lines : undefined;
  const start = performance.now();
  const timer = setInterval(() => say("正在提取用药信息 · " + elapsed(start) + " 秒"), 1000);
  try {
    const data = await api("extract", JSON.stringify({text, language, source, lines}), "application/json");
    selectedLanguage = language;
    showResults(data);
    const detail = data.timing ? "，其中服务排队 " + data.timing.queue.toFixed(1) + " 秒，处理 " + data.timing.work.toFixed(1) + " 秒" : "";
    say("文字提取共 " + elapsed(start) + " 秒" + detail + "。");
  } finally {
    clearInterval(timer);
  }
}

function elapsed(start) {
  return ((performance.now() - start) / 1000).toFixed(1);
}

async function readPhoto(blob) {
  if (blob.size > 12 * 1024 * 1024) throw new Error("图片超过 12 MB，请裁剪后上传。");
  home();
  setPhoto(blob);
  el("home").hidden = true;
  const start = performance.now();
  let label = "正在上传图片", previewTime = "", finished = false;
  const update = () => say(label + " · 已用 " + elapsed(start) + " 秒");
  update();
  progress("ocr");
  const timer = setInterval(update, 1000);
  function receive(event) {
    if (event.state === "error") throw new Error(event.error);
    if (event.state === "empty") {
      finished = true;
      el("recover").hidden = false;
      say("没有识别到文字，请对准说明书的文字区域。");
      return;
    }
    if (event.state === "preview" || event.state === "final") {
      transcription = event.ocr;
      el("source").value = transcription.text;
      showResults(event.result);
      if (event.state === "preview") {
        previewTime = elapsed(start);
        el("workTitle").textContent = "初步结果 · 小字待复核";
        el("copy").hidden = el("saveMedicine").hidden = true;
        label = "已显示初步结果，正在复核原图小字";
        update();
      } else {
        finished = true;
        say((previewTime ? "初步结果 " + previewTime + " 秒，" : "") + "最终结果 " + elapsed(start) + " 秒。");
      }
      return;
    }
    const stages = {ocr:"图片识字",extract:"提取用药信息",review:"复核原图小字"};
    label = (event.state === "waiting" ? "正在排队 · " : "正在") + stages[event.stage];
    progress(event.stage);
    update();
  }
  try {
    const response = await fetch("/api/read-photo", {method:"POST",headers:{"Content-Type":blob.type || "application/octet-stream",...patientHeaders()},body:blob});
    if (response.status === 401) lockPatient();
    if (!response.ok) throw new Error((await response.json()).error || "图片识别失败。");
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let pending = "";
    for (;;) {
      const {value,done} = await reader.read();
      pending += decoder.decode(value, {stream:!done});
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) if (line) receive(JSON.parse(line));
      if (done) break;
    }
    if (!finished) throw new Error("识别连接中断，请重新上传。");
  } catch (error) {
    home();
    throw error;
  } finally {
    clearInterval(timer);
  }
}

async function openCamera() {
  if (busy) return;
  const request = ++cameraRequest;
  el("home").hidden = el("recover").hidden = true;
  el("viewfinder").hidden = false;
  el("capture").disabled = true;
  say("正在打开相机…");
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {facingMode: {ideal: "environment"}, width: {ideal: 1920}}
    });
    if (request !== cameraRequest) {
      media.getTracks().forEach(track => track.stop());
      return;
    }
    stream = media;
    el("video").srcObject = stream;
    await el("video").play();
    if (request !== cameraRequest) return;
    el("capture").disabled = false;
    say("");
  } catch (error) {
    if (request !== cameraRequest) return;
    releaseCamera();
    el("home").hidden = false;
    say(error.name === "NotAllowedError" ? "相机权限未开启，可以上传图片。" : "当前无法使用相机，可以上传图片。");
  }
}

el("camera").onclick = el("retry").onclick = openCamera;
el("cancelCamera").onclick = () => { releaseCamera(); el("home").hidden = false; say(""); };
el("capture").onclick = () => run(async () => {
  const video = el("video");
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  if (!canvas.width || !canvas.height) throw new Error("相机正在准备，请稍后再拍。");
  canvas.getContext("2d").drawImage(video, 0, 0);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .94));
  if (!blob) throw new Error("未能采集画面，请重新拍照。");
  await readPhoto(blob);
});
el("upload").onclick = () => el("file").click();
const dropZone = document.querySelector(".intake");
dropZone.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
  dropZone.classList.toggle("dragging", !busy);
});
dropZone.addEventListener("dragleave", event => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (busy) return;
  const files = event.dataTransfer.files;
  if (files.length !== 1) {
    say("请一次拖入一张说明书图片。");
    return;
  }
  const file = files[0];
  run(() => readPhoto(file));
});
el("file").onchange = event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) run(() => readPhoto(file));
};
el("paste").onclick = () => { home(); showEditor(); };
el("manual").onclick = showEditor;
el("new").onclick = () => { home(); el(mobile.matches ? "camera" : "upload").focus(); };
el("edit").onclick = showEditor;
el("cancelEdit").onclick = () => {
  el("source").value = result.text;
  el("language").value = selectedLanguage;
  showResults(result);
};
el("editor").onsubmit = event => { event.preventDefault(); run(extract); };
el("example").onclick = () => run(async () => {
  const response = await fetch("/leaflet.jpg");
  if (!response.ok) throw new Error("示例图片未能载入，请重新打开页面。");
  await readPhoto(await response.blob());
});
el("copy").onclick = copyResults;
el("source").addEventListener("input", countChars);
el("toggleSource").onclick = () => showSource(el("review").hidden);
mobile.addEventListener("change", () => {
  if (result && el("editor").hidden) showSource(!mobile.matches);
});
el("thumb").onclick = () => { el("large").src = photoURL; el("zoom").showModal(); };
el("closeZoom").onclick = () => el("zoom").close();
window.addEventListener("pagehide", releaseCamera);
window.addEventListener("pageshow", () => {
  if (el("work").hidden && el("recover").hidden && el("viewfinder").hidden && !busy) el("home").hidden = false;
});
