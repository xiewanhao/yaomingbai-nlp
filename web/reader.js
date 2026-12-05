"use strict";

const el = id => document.getElementById(id);
const names = {
  DOSE: "剂量", FREQ: "频次", ROUTE: "给药途径", DURATION: "疗程",
  POP: "人群", COND: "条件", MODAL: "限制性表述"
};
const summaryFields = [
  ["DOSE", "单次剂量"], ["FREQ", "用药频次"], ["ROUTE", "给药途径"], ["DURATION", "疗程"]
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
    response = await fetch("/api/" + path, {method: "POST", headers: {"Content-Type": type}, body});
  } catch {
    throw new Error("连接不上本机识别服务，请确认 serve_reader.py 仍在运行。");
  }
  const data = await response.json().catch(() => ({}));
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
  for (const item of result.entities) {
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
  result = data;
  el("workTitle").textContent = "原文核对";
  el("work").hidden = el("results").hidden = false;
  el("home").hidden = el("recover").hidden = el("editor").hidden = true;
  el("count").textContent = (data.language === "zh" ? "中文" : "英文") + " · " + data.entities.length + " 项";
  el("engine").textContent = data.engine || "";
  el("engine").hidden = !data.engine;
  el("copy").hidden = !data.entities.length;
  renderSummary(data.entities);
  renderLegend(data.entities);
  renderEvidence();
  showPhotoLines(null);
  const groups = el("groups");
  groups.replaceChildren();
  for (const [label, title] of Object.entries(names)) {
    const found = data.entities.filter(entity => entity.label === label);
    if (!found.length) continue;
    const row = document.createElement("div");
    const heading = document.createElement("strong");
    const list = document.createElement("div");
    row.className = "row";
    row.dataset.type = label;
    heading.textContent = title;
    for (const item of found) {
      const button = document.createElement("button");
      button.className = "chip";
      button.textContent = chipText(item);
      button.entity = item;
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => locate(item);
      list.append(button);
    }
    row.append(heading, list);
    groups.append(row);
  }
  el("tip").textContent = data.entities.length ? "点击词条可定位到原文。" : "这段文字中未提取到目标信息，可展开原文核对。";
  showSource(!mobile.matches);
  say("");
  el("resultTitle").focus({preventScroll: true});
}

function renderSummary(entities) {
  const summary = el("summary");
  summary.replaceChildren();
  summary.hidden = !entities.some(item => summaryFields.some(([label]) => item.label === label));
  for (const [label, title] of summaryFields) {
    const found = entities.filter(item => item.label === label);
    const cell = document.createElement("div");
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    cell.dataset.type = label;
    term.textContent = title;
    if (found.length) {
      value.textContent = chipText(found[0]);
      if (found.length > 1) {
        const more = document.createElement("span");
        more.className = "more";
        more.textContent = "等 " + found.length + " 处";
        value.append(more);
      }
      const button = document.createElement("button");
      button.entity = found[0];
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", title + "：" + chipText(found[0]) + "，定位到原文");
      button.onclick = () => locate(found[0]);
      button.append(term, value);
      cell.append(button);
    } else {
      value.className = "empty";
      value.textContent = "原文未写明";
      cell.append(term, value);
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
  for (const [label, title] of Object.entries(names)) {
    const found = result.entities.filter(item => item.label === label).map(chipText);
    if (found.length) lines.push(title + "：" + [...new Set(found)].join("；"));
  }
  lines.push("", "原文：", result.text, "", "以上为文字抽取结果，不构成用药建议。");
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
  } catch {
    say("浏览器不允许写入剪贴板，请手动选择原文复制。");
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
  const data = await api("extract", JSON.stringify({text, language, source, lines}), "application/json");
  selectedLanguage = language;
  showResults(data);
}

async function readPhoto(blob) {
  if (blob.size > 12 * 1024 * 1024) throw new Error("图片超过 12 MB，请裁剪后上传。");
  home();
  setPhoto(blob);
  el("home").hidden = true;
  progress("ocr");
  say("正在识别文字…");
  let data;
  try {
    data = await api("ocr", blob, blob.type || "application/octet-stream");
  } catch (error) {
    el("home").hidden = false;
    setPhoto(null);
    throw error;
  }
  transcription = {text: data.text, lines: data.lines || []};
  el("source").value = data.text;
  if (!data.text.trim()) {
    el("recover").hidden = false;
    say("没有识别到文字，请对准说明书的文字区域。");
    return;
  }
  showEditor();
  await extract();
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
