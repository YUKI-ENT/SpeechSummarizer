const element = id => document.getElementById(id);
let generation = 0;
async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("取得できませんでした (" + response.status + ")");
  return response.json();
}
function render(action) {
  const current = ++generation;
  element("body").textContent = "";
  action(current).catch(error => {
    if (current === generation) element("body").textContent = error.message;
  });
}
read("/api/sessions/basic").then(data => {
  for (const item of data.items) {
    const option = new Option(item.label, item.name);
    option.dataset.patient = item.patient_id;
    element("sessions").add(option);
  }
}).catch(error => { element("body").textContent = error.message; });
element("sessions").onchange = event => render(async current => {
  element("results").replaceChildren();
  const option = event.target.selectedOptions[0];
  element("patient").value = option.dataset.patient || "";
  if (!option.value) return;
  const record = await read("/api/session/" + encodeURIComponent(option.value));
  if (current === generation) element("body").textContent = record.text;
});
element("search").onclick = () => render(async current => {
  element("sessions").selectedIndex = 0;
  element("results").replaceChildren();
  const patient = element("patient").value.trim();
  if (!patient) return;
  const query = "?patient_id=" + encodeURIComponent(patient);
  for (const [label, list, detail, field] of [
    ["要約", "/api/llm/history", "/api/llm/history/item/", "summary"],
    ["メモ", "/api/memos", "/api/memos/", "draft"]
  ]) {
    const data = await read(list + query);
    if (current !== generation) return;
    for (const item of data.items) {
      const button = document.createElement("button");
      button.textContent = label + " " + (item.label || item.title);
      button.onclick = () => render(async selection => {
        const record = await read(detail + encodeURIComponent(item.id));
        if (selection === generation) element("body").textContent = record[field];
      });
      element("results").append(button);
    }
  }
  if (!element("results").childElementCount) element("body").textContent = "該当する要約・メモはありません。";
});
