function make(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter(child => child !== null && child !== undefined));
  return node;
}

async function api(url, body) {
  let response;
  try {
    response = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("Сервер не відповідає. Перевірте, чи запущено app.py.");
  }
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Помилка сервера.");
  return result;
}

const KINDS = {
  oocyte: ["Яйцеклітина", "Яйцеклітини"], embryo: ["Ембріон", "Ембріони"], sperm: ["Сперма", "Сперма"], fetus: ["Плід", "Плід"],
};

const born = patient => patient.about ? `, ${patient.about}` : "";

const inClinics = patient => patient.clinics?.length ? `, клініка: ${patient.clinics.map(clinic => clinic.name).join(", ")}` : "";

function patientLink(patient) {
  const link = make("a", "", patient.name);
  link.href = `/patients#${patient.id}`;
  return link;
}

const STATUS = {
  created: "новий запис", matched: "знайдено в базі, документ додано", confirmed: "вибрано вручну",
  review: "схожий пацієнт уже є: виберіть, чий це документ", unidentified: "немає даних, за якими його впізнати: перевірте, чи адмін створив поля для імені, і витягніть поля ще раз",
};

function patientCard(record, changed) {
  const card = make("div", "patient" + (record.patient ? "" : " open"));
  card.append(make("div", "", "Пацієнт: ", record.patient ? make("b", "", patientLink(record.patient), born(record.patient)) : make("b", "", "не вибрано"),
    ` (${STATUS[record.status]})`, record.clinic ? `. Клініка: ${record.clinic.name}` : ""));
  if (record.changes?.length) {
    card.append(make("ul", "", ...record.changes.map(change =>
      make("li", "", `${change.name}: `, change.old ? make("s", "", change.old) : null, change.old ? " → " : "", make("b", "", change.new), change.old ? "" : " (додано)"))));
  }
  if (record.specimens?.length) {
    card.append(make("div", "muted", "Спецімени:"), make("ul", "", ...record.specimens.map(one => make("li", "",
      make("b", "", KINDS[one.kind][0]), one.fields.length ? `: ${one.fields.map(field => `${field.name}: ${field.value}`).join("; ")}` : "",
      make("span", "muted", `${one.page ? `, стор. ${one.page}` : ""}${one.loose ? ", пацієнта не вибрано" : ""}`)))));
  }
  for (const name of new Set((record.groups || []).map(one => one.group))) {
    card.append(make("div", "muted", `${name}:`), make("ul", "", ...record.groups.filter(one => one.group === name).map(one => make("li", "",
      one.fields.map(field => `${field.name}: ${field.value}`).join("; "),
      make("span", "muted", `${one.page ? `, стор. ${one.page}` : ""}${one.loose ? ", пацієнта не вибрано" : ""}`)))));
  }
  if (!record.patient && record.facts.length) {
    card.append(make("div", "muted", "У документі: " + record.facts.map(fact => `${fact.name}: ${fact.value}`).join("; ")));
  }

  const error = make("div", "error");
  const choose = async patient => {
    for (const button of card.querySelectorAll("button")) button.disabled = true;
    try {
      changed(await api(`/api/records/${record.id}/patient`, { patient }));
    } catch (problem) {
      error.textContent = problem.message;
      for (const button of card.querySelectorAll("button")) button.disabled = false;
    }
  };
  const option = (patient, detail) => {
    const button = make("button", "", "Це цей пацієнт");
    button.onclick = () => choose(patient.id);
    return make("div", "option", button, make("span", "", patientLink(patient), born(patient), inClinics(patient), detail ? make("span", "muted", ` ${detail}`) : null));
  };
  const picker = make("div", "picker");
  for (const candidate of record.candidates) {
    picker.append(option(candidate, [
      candidate.agree.length ? `збігається: ${candidate.agree.join(", ")}` : "",
      candidate.differ.length ? `відрізняється: ${candidate.differ.join(", ")}` : "",
    ].filter(Boolean).join("; ")));
  }
  const search = make("input");
  search.type = "search";
  search.placeholder = "Знайти іншого пацієнта";
  search.setAttribute("aria-label", search.placeholder);
  const found = make("div");
  let latest = 0;
  search.oninput = async () => {
    const mine = ++latest;
    try {
      const patients = search.value.trim() ? await api("/api/patients?q=" + encodeURIComponent(search.value)) : [];
      if (mine === latest) found.replaceChildren(...patients.slice(0, 8).filter(p => p.id !== record.patient?.id).map(p => option(p)));
    } catch (problem) {
      error.textContent = problem.message;
    }
  };
  const fresh = make("button", "", "Створити нового пацієнта");
  fresh.onclick = () => choose(null);
  picker.append(make("div", "option", search, fresh), found);
  if (record.patient) {
    const details = make("details", "", make("summary", "", "Це не той пацієнт"), picker);
    card.append(details);
  } else {
    card.append(picker);
  }
  card.append(error);
  return card;
}
