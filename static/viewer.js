const element = id => document.getElementById(id);
let patientGeneration = 0;

async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("取得できませんでした (" + response.status + ")");
  return response.json();
}

function log(message) {
  const entry = document.createElement("div");
  entry.textContent = new Date().toLocaleTimeString() + " " + message;
  element("log").prepend(entry);
}

element("btnToggleLog").onclick = event => {
  const shown = document.body.classList.toggle("log-shown");
  document.body.classList.toggle("log-collapsed", !shown);
  event.currentTarget.setAttribute("aria-pressed", String(shown));
};

read("/api/sessions").then(data => {
  for (const {patient_id, patient_info} of data.items) {
    const label = patient_info?.name ? patient_id + " | " + patient_info.name : patient_id;
    element("patients").add(new Option(label, patient_id));
  }
}).catch(error => { element("timeline").textContent = error.message; });

function patientDetails(id, info) {
  if (!info) return;
  const [year, month, day] = (info.dob || "").split(/[-/]/).map(Number);
  const today = new Date();
  const beforeBirthday = today.getMonth() + 1 < month ||
    (today.getMonth() + 1 === month && today.getDate() < day);
  const age = year && month && day ? (today.getFullYear() - year - Number(beforeBirthday)) + "歳" : "";
  for (const [label, value] of [
    ["ID", id], ["氏名", info.name], ["生年月日", info.dob],
    ["性別", ({"1": "男", "2": "女"})[info.gender] || info.gender], ["年齢", age]
  ]) {
    const row = document.createElement("div");
    row.className = "info-row";
    const key = document.createElement("span");
    key.className = "info-label";
    key.textContent = label;
    row.append(key, value || "-");
    element("patientInfo").append(row);
  }
}

function addCard(label, card) {
  const button = document.createElement("button");
  button.className = "sidebar-item";
  button.textContent = label;
  button.onclick = () => {
    element("results").querySelector(".sidebar-item--current")?.classList.remove("sidebar-item--current");
    button.classList.add("sidebar-item--current");
    card.scrollIntoView({block: "start"});
  };
  element("results").append(button);
  element("timeline").append(card);
}

async function loadText(target, path, field) {
  target.textContent = "読み込み中…";
  try {
    target.textContent = (await read(path))[field] || "本文はありません。";
  } catch (error) {
    target.textContent = error.message;
  }
}

const visibleCards = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    visibleCards.unobserve(entry.target);
    entry.target.querySelector("select")?.onchange?.();
    const memo = entry.target.dataset.memo;
    if (memo) loadText(entry.target.querySelector("pre"), "/api/memos/" + encodeURIComponent(memo), "draft");
  }
});

function addVisit(session, first) {
  const card = element("visit").content.firstElementChild.cloneNode(true);
  const label = session.date + " " + session.time + "　" +
    (session.chart_branch == null ? "枝番不明" : "枝番 " + session.chart_branch);
  card.querySelector(".karte-date").textContent = label;
  const approved = session.approved_file;
  const files = session.llm_files;
  const badge = card.querySelector(".badge");
  badge.classList.add(approved ? "badge-approved" : "badge-draft");
  badge.textContent = approved ? "確定済" : files.length ? "下書き" : "ASRのみ";

  const details = card.querySelector("details");
  const asr = card.querySelector(".asr-text");
  details.ontoggle = () => {
    if (details.open && !asr.textContent) {
      loadText(asr, "/api/session/" + encodeURIComponent(session.session_txt), "text");
    }
  };
  details.open = first || session.is_current;
  const select = card.querySelector("select");
  for (const file of files) {
    const [, model, prompt, stamp] = file.split("__");
    const description = [model, prompt, stamp?.replace(/\.txt$/, "")].filter(Boolean).join(" / ");
    select.add(new Option((description || file) + (file === approved ? " [確定]" : ""), file));
  }
  if (files.length) {
    if (files.includes(approved)) select.value = approved;
    select.onchange = () => {
      // Each selection owns its output, even if an earlier request finishes later.
      const output = card.querySelector(".llm-text").cloneNode(false);
      card.querySelector(".llm-text").replaceWith(output);
      loadText(output, "/api/llm/history/item/" + encodeURIComponent(select.value), "summary");
    };
    visibleCards.observe(card);
  } else {
    select.hidden = true;
    card.querySelector(".llm-text").textContent = "AIに未送信";
  }
  addCard(label, card);
}

function addMemo(item) {
  const card = document.createElement("article");
  card.className = "card karte-card";
  card.dataset.memo = item.id;
  const heading = document.createElement("strong");
  heading.className = "karte-card-hd";
  heading.textContent = item.title || "音声メモ";
  const body = document.createElement("pre");
  body.className = "asr-text";
  card.append(heading, body);
  addCard(heading.textContent, card);
  visibleCards.observe(card);
}

async function showPatient(patient) {
  const generation = ++patientGeneration;
  visibleCards.disconnect();
  element("results").replaceChildren();
  element("patientInfo").replaceChildren();
  element("sidebarPid").textContent = patient;
  const timeline = element("timeline");
  timeline.textContent = patient ? "読み込み中…" : "カルテNoを選択または入力してください";
  if (!patient) return;
  const pid = encodeURIComponent(patient);
  const [visits, memos] = await Promise.allSettled([
    read("/api/patient/" + pid + "/sessions"), read("/api/memos?patient_id=" + pid)
  ]);
  if (generation !== patientGeneration) return;
  timeline.replaceChildren();
  if (visits.status === "fulfilled") {
    patientDetails(patient, visits.value.patient_info);
    visits.value.sessions.forEach((session, index) => addVisit(session, index === 0));
  }
  if (memos.status === "fulfilled") memos.value.items.forEach(addMemo);
  if (visits.status === "rejected" || memos.status === "rejected") {
    timeline.append("一部の履歴を取得できませんでした。");
  } else if (!timeline.childNodes.length) {
    timeline.textContent = "該当する記録はありません。";
  }
  log("受診履歴を表示しました");
}

element("patients").onchange = event => {
  element("patient").value = event.target.value;
  showPatient(event.target.value);
};
element("lookup").onsubmit = event => {
  event.preventDefault();
  const patient = element("patient").value.trim();
  element("patients").value = patient;
  showPatient(patient);
};
