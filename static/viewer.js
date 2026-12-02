const element = id => document.getElementById(id);
let patientGeneration = 0;
let recordGeneration = 0;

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

const sessions = read("/api/sessions/basic");
sessions.then(data => {
  for (const patient of new Set(data.items.map(item => item.patient_id))) {
    element("patients").add(new Option(patient, patient));
  }
}).catch(error => { element("body").textContent = error.message; });

function addRecord(label, path, field) {
  const button = document.createElement("button");
  button.className = "sidebar-item";
  button.textContent = label;
  button.onclick = async () => {
    const generation = ++recordGeneration;
    element("results").querySelector(".sidebar-item--current")?.classList.remove("sidebar-item--current");
    button.classList.add("sidebar-item--current");
    element("heading").textContent = label;
    element("body").textContent = "読み込み中…";
    try {
      const record = await read(path);
      if (generation !== recordGeneration) return;
      element("body").textContent = record[field] || "本文はありません。";
      log("記録を表示しました");
    } catch (error) {
      if (generation === recordGeneration) element("body").textContent = error.message;
    }
  };
  element("results").append(button);
}

async function showPatient(patient) {
  const generation = ++patientGeneration;
  ++recordGeneration;
  element("results").replaceChildren();
  element("heading").textContent = "診療記録";
  element("sidebarPid").textContent = patient;
  element("body").textContent = patient ? "読み込み中…" : "カルテNoを選択または入力してください";
  if (!patient) return;
  const query = "?patient_id=" + encodeURIComponent(patient);
  const groups = await Promise.allSettled([
    sessions, read("/api/llm/history" + query), read("/api/memos" + query)
  ]);
  if (generation !== patientGeneration) return;
  const errors = [];
  for (const [index, group] of groups.entries()) {
    if (group.status === "rejected") {
      errors.push(group.reason.message);
      continue;
    }
    for (const item of group.value.items) {
      if (index === 0) {
        if (item.patient_id === patient) addRecord("診療記録 " + item.label, "/api/session/" + encodeURIComponent(item.name), "text");
      } else if (index === 1) {
        addRecord("要約 " + item.label, "/api/llm/history/item/" + encodeURIComponent(item.id), "summary");
      } else {
        addRecord("メモ " + (item.title || item.label), "/api/memos/" + encodeURIComponent(item.id), "draft");
      }
    }
  }
  const first = element("results").firstElementChild;
  if (first) first.click();
  else element("body").textContent = errors.length ? errors[0] : "該当する記録はありません。";
  if (errors.length) element("results").append("一部の履歴を取得できませんでした。");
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
