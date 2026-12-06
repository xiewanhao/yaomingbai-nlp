"use strict";

// Everything in this file is loaded only by the opt-in design preview.
(() => {
  document.querySelector('meta[name="theme-color"]').content = "#102c49";
  document.querySelector(".brand-context").textContent = "个人用药工作台";
  const auth = byId("authGate");
  const loginPanel = node("div", undefined, "login-panel");
  loginPanel.append(...auth.children);
  const cover = node("div", undefined, "login-cover");
  const coverTitle = node("p", undefined, "cover-title");
  coverTitle.append("我的用药", document.createElement("br"), "手册");
  cover.append(coverTitle, node("p", "说明书识别 / 每日用药计划", "cover-caption"));
  auth.append(cover, loginPanel);
  const password = byId("accountPassword");
  const wrapper = node("div", undefined, "password-field");
  const passwordLabel = password.closest("label");
  passwordLabel.htmlFor = password.id;
  passwordLabel.after(wrapper);
  const reveal = actionButton("显示", () => {
    const show = password.type === "password";
    password.type = show ? "text" : "password";
    reveal.textContent = show ? "隐藏" : "显示";
    reveal.setAttribute("aria-label", show ? "隐藏密码" : "显示密码");
    reveal.setAttribute("aria-pressed", String(show));
  });
  reveal.setAttribute("aria-label", "显示密码");
  reveal.setAttribute("aria-pressed", "false");
  wrapper.append(password, reveal);

  const archiveHeading = document.querySelector(".patient-title");
  const headingCopy = node("div", undefined, "archive-heading-copy");
  const date = node("p", new Intl.DateTimeFormat("zh-CN", {
    month:"long",day:"numeric",weekday:"long"
  }).format(new Date()), "archive-date");
  const overview = node("p", "", "archive-overview");
  headingCopy.append(date, archiveHeading.querySelector("h1"), overview, byId("scanNext"));
  archiveHeading.append(headingCopy);
  byId("scanNext").textContent = "＋ 识别新药品";
  document.addEventListener("archiveupdated", () => {
    overview.textContent = "已存 " + currentArchive.medicines.length + " 种药品　/　"
      + currentArchive.plan.active_count + " 种在每日计划中";
  });

  const schedule = byId("timeList").closest("section");
  const medicines = byId("medicineList").closest("section");
  const toolbar = node("div", undefined, "archive-switch");
  toolbar.setAttribute("role", "group");
  toolbar.setAttribute("aria-label", "选择档案内容");
  schedule.before(toolbar);
  const panels = [schedule, medicines];
  const buttons = panels.map((panel, index) => {
    panel.id = index ? "savedPanel" : "schedulePanel";
    const button = actionButton(index ? "存档药品" : "每日时间表", () => select(index));
    button.setAttribute("aria-controls", panel.id);
    toolbar.append(button);
    return button;
  });
  function select(active) {
    panels.forEach((panel,index) => {
      panel.hidden = index !== active;
      buttons[index].setAttribute("aria-pressed", String(index === active));
    });
  }
  select(0);
  const advice = byId("dailyAdvice").closest("section");
  const fold = document.createElement("details");
  fold.open = matchMedia("(min-width: 701px)").matches;
  fold.append(node("summary", "饮食与生活建议"), byId("dailyAdvice"));
  advice.replaceChildren(fold);
  advice.classList.add("advice-panel");

  byId("intakeTitle").textContent = "识别药品说明书";
  document.querySelector(".intake .eyebrow").remove();
  document.querySelector(".intake .lead").textContent = "上传或拍摄说明书，查看用法用量、特殊人群与禁忌，并逐条核对原文。";
})();
