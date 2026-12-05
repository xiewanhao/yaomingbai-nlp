"use strict";

const el = id => document.getElementById(id);
const names = {
  DOSE: "剂量", FREQ: "频次", ROUTE: "给药途径", DURATION: "疗程",
  POP: "人群", COND: "条件", MODAL: "限制性表述"
};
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
    busy = false;
  }
}

async function api(path, body, type) {
  const response = await fetch("/api/" + path, {method: "POST", headers: {"Content-Type": type}, body});
  const data = await response.json();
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
  say("");
}

function showEditor() {
  el("workTitle").textContent = result ? "校对说明书" : "输入说明书";
  el("home").hidden = el("recover").hidden = true;
  el("work").hidden = false;
  el("editor").hidden = false;
  el("results").hidden = el("review").hidden = el("toggleSource").hidden = true;
  el("cancelEdit").hidden = !result;
  el("go").textContent = result ? "重新提取" : "提取信息";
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

function locate(item, button) {
  renderEvidence(item);
  for (const other of el("groups").querySelectorAll("button")) {
    other.setAttribute("aria-pressed", String(other === button));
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
      button.textContent = item.table_unit && !item.text.endsWith(item.table_unit)
        ? item.text + item.table_unit : item.text;
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => locate(item, button);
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

async function extract() {
  const text = el("source").value;
  if (!text.trim() || Array.from(text).length > 12000) {
    showEditor();
    say("请输入 1 至 12000 字的说明书原文。");
    return;
  }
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
