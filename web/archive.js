"use strict";

let patientToken = "";
let registration = false;
let currentArchive = {medicines: [], plan: {}};
let editingMedicine = null;
const byId = id => document.getElementById(id);
function patientHeaders() {
  return patientToken ? {Authorization: "Bearer " + patientToken} : {};
}
function lockPatient() {
  patientToken = "";
  location.reload();
}
window.addEventListener("pagehide", () => { patientToken = ""; });
window.addEventListener("pageshow", e => { if (e.persisted) lockPatient(); });
async function patientRequest(path, data = {}) {
  const r = await fetch("/api/" + path, {method:"POST", cache:"no-store",
    headers:{"Content-Type":"application/json", ...patientHeaders()}, body:JSON.stringify(data)});
  const value = await r.json();
  if (r.status === 401 && patientToken) lockPatient();
  if (!r.ok) throw new Error(value.error || "请求未完成，请重试。");
  return value;
}
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function actionButton(text, handler) {
  const b = node("button",text);
  b.type = "button"; b.onclick = handler;
  return b;
}
function switchPane(reader) {
  byId("readerPane").hidden = !reader;
  byId("archivePane").hidden = reader;
  byId("navReader").setAttribute("aria-current",reader ? "page" : "false");
  byId("navArchive").setAttribute("aria-current",reader ? "false" : "page");
  if (!reader) releaseCamera();
  window.scrollTo(0,0);
}
function renderArchive(data) {
  currentArchive = data;
  document.dispatchEvent(new Event("archiveupdated"));
  const p = data.plan, warnings = byId("archiveAlerts");
  warnings.replaceChildren();
  if (p.alerts.length) {
    const box = node("section",undefined,"drug-alert");
    box.append(node("h2","用药警示"));
    for (const a of p.alerts) {
      const item=node("div",undefined,a.kind==="stop" ? "high-risk" : "review-risk");
      item.append(node("strong",a.title),node("p",a.detail)); box.append(item);
    }
    warnings.append(box);
  }
  const time = byId("timeList"); time.replaceChildren();
  if (p.held.length) time.append(node("p","联用警示待药师核对，以下药品暂不生成时间安排："+p.held.join("、"),"warning-text"));
  if (p.pending.length) time.append(node("p","待确认服用时间："+p.pending.join("、"),"subtle"));
  if (!p.active_count) time.append(node("p","识别药品后，选择“加入每日计划”即可在这里查看。","subtle"));
  if (p.schedule.length) {
    const list=node("ol",undefined,"time-list");
    for (const s of p.schedule) {
      const row=node("li"), info=node("div");
      info.append(node("strong",s.name),node("p",[s.meal || "餐时未确认",s.dose || "用量未记录"].join(" · ")));
      row.append(node("time",s.time),info); list.append(row);
    }
    time.append(list);
    time.append(node("p","时刻来自你确认的计划。同一时刻列出的药品是否能一起服用，以医嘱和药师核对结果为准。","subtle"));
  }
  const medicines=byId("medicineList"); medicines.replaceChildren();
  if (!data.medicines.length) medicines.append(node("p","还没有存档药品。","subtle"));
  for (const m of data.medicines) {
    const entry=node("article",undefined,"medicine-item");
    entry.append(node("h3",m.name),node("p",m.active ? "每日计划中" : "仅存档","subtle"));
    if (m.ingredients.length) entry.append(node("p","活性成分："+m.ingredients.join("、")));
    const tools=node("div",undefined,"medicine-actions");
    tools.append(actionButton("查看 / 编辑",()=>openMedicine(m)),actionButton("删除",async()=>{
      if (!confirm("从你的存档和每日计划中删除“"+m.name+"”？")) return;
      try { renderArchive(await patientRequest("delete", {id:m.id,revision:m.revision})); }
      catch(e){byId("archiveMessage").textContent=e.message;}
    }));
    entry.append(tools); medicines.append(entry);
  }
  const adv=byId("dailyAdvice"); adv.replaceChildren();
  if (!p.active_count) { adv.append(node("p","加入每日计划后，按全部计划药品汇总。","subtle")); return; }
  const adviceTitles={ban:"明确禁忌的饮食",avoid:"建议避免或限制",recommend:"说明书建议的饮食",verify:"需要核对的饮食要求",life:"生活提醒",interaction_text:"药物相互作用原文"};
  for (const [key,title] of Object.entries(adviceTitles)) {
    const rows=p.advice[key]||[];
    if (!rows.length && !["recommend","avoid","ban"].includes(key)) continue;
    const group=node("section",undefined,"advice-group"); group.append(node("h3",title));
    if (!rows.length) group.append(node("p","已录入的说明书未识别到该类明确信息。","subtle"));
    const grouped=new Map();
    for (const r of rows) {
      const k=r.quote;
      if (!grouped.has(k)) grouped.set(k,{entries:[],examples:r.examples||[]});
      grouped.get(k).entries.push(r.drug+" · "+r.section);
    }
    for (const [quote,detail] of grouped) {
      const li=node("div",undefined,"advice-item");
      li.append(node("p",quote));
      if(detail.examples.length) li.append(node("p","对应食物举例："+detail.examples.join("；"),"subtle"));
      li.append(node("small",detail.entries.join(" / ")));group.append(li);
    }
    adv.append(group);
  }
  for (const idea of p.ideas) adv.append(node("p",idea,"food-idea"));
  adv.append(node("p","提示覆盖已录入的说明书和已确认成分。未提示的组合仍可能有相互作用，变更用药前请向药师核对。","subtle"));
}

byId("authSwitch").onclick=()=>{
  registration=!registration;
  byId("authGate").querySelector("h1").textContent=registration ? "注册个人账号" : "登录药明白";
  byId("authSubmit").textContent=registration ? "注册并登录" : "登录";
  byId("authSwitch").textContent=registration ? "已有账号，去登录" : "注册新账号";
  byId("accountPassword").autocomplete=registration ? "new-password" : "current-password";
  byId("authRules").hidden=!registration;
  for(const [id,pattern,title] of [
    ["accountName","(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9]{2,48}","账号须同时包含英文字母和数字，共 2–48 位。"],
    ["accountPassword","(?=.*[A-Za-z])(?=.*[0-9]).+","密码须同时包含英文字母和数字，共 8–128 位，可加符号。"]
  ]){
    const field=byId(id);
    if(registration){field.pattern=pattern;field.title=title;field.setAttribute("aria-describedby","authRules");}
    else{field.removeAttribute("pattern");field.removeAttribute("title");field.removeAttribute("aria-describedby");}
  }
  byId("authMessage").textContent="";
};
byId("authForm").onsubmit=async e=>{
  e.preventDefault();const b=byId("authSubmit");b.disabled=true;
  try {
    const u=await patientRequest(registration?"register":"login",{name:byId("accountName").value,password:byId("accountPassword").value});
    patientToken=u.token;byId("accountPassword").value="";
    renderArchive(await patientRequest("archive"));
    byId("signedName").textContent=u.name;byId("authGate").hidden=true;byId("signedIn").hidden=false;
    switchPane(false);
  } catch(err){ byId("authMessage").textContent=err.message; } finally{b.disabled=false;}
};
byId("signOut").onclick=async()=>{try{await patientRequest("logout");}finally{lockPatient();}};
byId("navArchive").onclick=async()=>{switchPane(false);try{renderArchive(await patientRequest("archive"));}catch(e){byId("archiveMessage").textContent=e.message;}};
byId("navReader").onclick=()=>switchPane(true);
byId("scanNext").onclick=()=>{home();switchPane(true);};
byId("saveMedicine").onclick=()=>openMedicine(null);
byId("closeMedicine").onclick=()=>byId("medicineDialog").close();
byId("medActive").onchange=()=>{
  byId("regimenFields").hidden=!byId("medActive").checked;
  byId("medConfirmed").required=byId("medActive").checked;
};
const anchors=[["早餐","08:00"],["午餐","12:00"],["晚餐","18:00"]];
for(const [label,t] of anchors){
  const line=node("label",undefined,"anchor-line"), check=node("input"), clock=node("input");
  check.type="checkbox";clock.type="time";clock.defaultValue=t;clock.setAttribute("aria-label",label+"时间");
  line.append(check, document.createTextNode(label),clock);byId("mealAnchors").append(line);
}
function hhmm(n){return String(Math.floor(n/60)).padStart(2,"0")+":"+String(n%60).padStart(2,"0");}
byId("draftTimes").onclick=()=>{
  const dir=Number(byId("mealDirection").value), rawGap=byId("mealGap").value, gap=Number(rawGap);
  const times=[];
  try{
    if(dir && (!rawGap || !Number.isInteger(gap) || gap<=0 || gap>360)) throw Error("请输入医嘱确认的餐前或餐后间隔分钟数。");
    for(const line of byId("mealAnchors").children){
      const [check,clock]=line.querySelectorAll("input");if(!check.checked)continue;
      if(!clock.value)throw Error("请填写所选餐次的时间。");
      const [h,m]=clock.value.split(":").map(Number), minute=h*60+m+dir*gap;
      if(minute<0||minute>=1440)throw Error("该时刻跨天，请按医嘱手动设置。");
      times.push(hhmm(minute));
    }
    if(!times.length)throw Error("请选择医嘱对应的餐次。");
    byId("medTimes").value=times.join("、");byId("medMeal").value=dir===0?"随餐":(dir<0?"餐前":"餐后")+gap+"分钟";
    byId("medConfirmed").checked=false;byId("medicineError").textContent="参考时间已填入，请核对后保存。";
  }catch(e){byId("medicineError").textContent=e.message;}
};
async function openMedicine(existing){
  const text=existing?.text || result?.text;
  if(!text)return;
  try{
    const info=await patientRequest("profile",{text});
    editingMedicine=existing || {id:crypto.randomUUID(),revision:0,text};
    byId("medicineForm").reset();
    byId("medName").value=existing?.name ?? info.name;
    byId("medIngredients").value=(existing?.ingredients ?? info.ingredients).join("、");
    byId("medDose").value=existing?.dose || "";
    byId("medMeal").value=existing?.meal ?? info.meal;
    byId("medTimes").value=(existing?.times||[]).join("、");
    byId("medActive").checked=existing?.active || false;
    byId("medActive").onchange();byId("medSource").textContent=text;
    byId("mealBuilder").open=false;
    if(info.template && !existing?.times?.length){
      const template=info.template;
      Array.from(byId("mealAnchors").children).forEach((row,i)=>{
        row.querySelector("input").checked=template.indices.includes(i);
      });
      byId("mealDirection").value=String(template.direction);
      byId("mealGap").value=template.minutes ?? "";
      byId("mealBuilder").open=true;
    }
    byId("medDirections").textContent=info.directions?"用法用量原文："+info.directions:"未识别到用法用量栏，请对照原件或处方填写。";
    byId("medicineError").textContent="";
    byId("medicineDialog").showModal();
  }catch(e){if(existing)byId("archiveMessage").textContent=e.message;else say(e.message);}
}
byId("medicineForm").onsubmit=async e=>{
  e.preventDefault();if(!editingMedicine)return;
  const btn=byId("commitMedicine");btn.disabled=true;
  try{
    const times=byId("medTimes").value.trim().split(/[，,、；;\s]+/u).filter(Boolean);
    const ingredients=byId("medIngredients").value.trim().split(/[，,、；;\n]+/u).map(s=>s.trim()).filter(Boolean);
    const data=await patientRequest("save",{...editingMedicine,name:byId("medName").value,
      ingredients,meal:byId("medMeal").value,times,dose:byId("medDose").value,
      active:byId("medActive").checked,confirmed:byId("medConfirmed").checked});
    byId("medicineDialog").close();renderArchive(data);switchPane(false);byId("archiveMessage").textContent="已保存到你的药物存档。";
  }catch(err){byId("medicineError").textContent=err.message;}finally{btn.disabled=false;}
};
