"use strict";

const byId = id => document.getElementById(id);
const el = (tag, value, cls) => {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  return node;
};
const pressed = (on, off) => {
  byId(on).setAttribute("aria-pressed", "true");
  byId(off).setAttribute("aria-pressed", "false");
};
const state = {papers: [], report: null, mode: "walk", version: 0, reportVersion: 0, imported: null,
  bench: null, benchVersion: 0, traceVersion: 0};
const link = (text, url) => {
  const a = el("a", text);
  a.href = url; a.target = "_blank"; a.rel = "noreferrer"; return a;
};
const pmcURL = (pmc, anchor = "") => "https://pmc.ncbi.nlm.nih.gov/articles/" +
  encodeURIComponent(pmc) + "/" + (anchor ? "#" + encodeURIComponent(anchor) : "");
async function api(route) {
  const response = await fetch("/api/" + route);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed.");
  return result;
}
async function post(route, body) {
  const response = await fetch("/api/" + route, {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed.");
  return result;
}
function status(message = "") {
  byId("status").textContent = message;
  byId("status").hidden = !message;
}
function modal(kind, title, wide = false) {
  byId("detail-kind").textContent = kind;
  byId("detail").classList.toggle("wide", wide);
  const body = byId("detail-body");
  body.replaceChildren(el("h2", title));
  if (!byId("detail").open) byId("detail").showModal();
  return body;
}
// Status is shown by colour, an icon and words together, never by colour alone.
const GLYPH = {ok:"✓", warning:"!", critical:"✕", info:"i", neutral:"–"};
function icon(kind, glyph = GLYPH[kind]) {
  const node = el("span", undefined, "icon");
  node.dataset.glyph = glyph; node.setAttribute("aria-hidden", "true");
  return node;
}
function badge(text, kind, glyph) {
  const node = el("span", undefined, "badge is-" + kind);
  node.append(icon(kind, glyph), text);
  return node;
}
const percent = (value, digits = 0) => (100 * value).toFixed(digits) + "%";
function hbar(value, kind) {
  const outer = el("div", undefined, "hbar" + (kind ? " is-" + kind : "")), inner = el("span");
  inner.style.width = (100 * Math.max(0, Math.min(1, value))).toFixed(1) + "%";
  outer.append(inner); return outer;
}
function appendTable(body, table) {
  body.append(el("h3", table.label + " · " + table.row), el("p", table.caption, "detailmeta"));
  const wrap = el("div", undefined, "tablewrap"), t = el("table");
  const head = t.createTHead().insertRow();
  for (const heading of ["Publication column headings", "Reported value"]) head.append(el("th", heading));
  const rows = t.createTBody();
  for (const c of table.columns) {
    const tr = rows.insertRow();
    tr.insertCell().textContent = c.headings.join(" › ");
    tr.insertCell().textContent = c.value;
  }
  wrap.append(t); body.append(wrap);
  for (const note of table.notes) body.append(el("p", note, "detailmeta"));
}
function source(finding) {
  const brief = state.report;
  const body = modal("Source in context", finding.outcome);
  const humanQuote = finding.reviewed_citation;
  const viewed = humanQuote?.kind === "text" ? {...finding, section:"Pharmacist supplied source text", citation:humanQuote,
    context:["", humanQuote.text, ""], focus:1} : humanQuote?.kind === "table"
    ? {...finding, section:"Pharmacist selected table evidence", context:null, candidate_context:null} : finding;
  body.append(el("p", [brief.pmcid, viewed.section || viewed.candidate_section, "Prompt " + finding.prompt_id].filter(Boolean).join(" · "), "detailmeta"));
  if (humanQuote?.kind === "table") {
    body.append(el("p","Pharmacist-selected table evidence","review-notice"));
    appendTable(body,humanQuote.table);
  }
  if (finding.publication_context) {
    body.append(el("h3","Published result and time point"),
      el("p",finding.publication_context,"focus"),
      el("p",finding.publication_section + " · original publication","detailmeta"));
  }
  const context = viewed.context || viewed.candidate_context;
  if (context) {
    if (!viewed.citation) body.append(el("p","Unverified retrieved text · inspect the paper before using it as evidence.","review-notice"));
    else body.append(el("h3","Passage cited by OutcomeCheck"));
    const block = el("div", undefined, "context");
    context.forEach((p, i) => block.append(el("p", p, i === viewed.focus || i === 1 ? "focus" : "")));
    body.append(block);
  } else {
    body.append(el("p","No passage passed the agent's source checks. Open the original report and review it manually."));
  }
  const sourceRange = (viewed.citation?.start !== undefined ? viewed.citation : null) || finding.candidate_citation;
  if (sourceRange) body.append(el("p", (viewed.citation ? "Source" : "Unverified candidate") +
    " characters " + sourceRange.start + "–" + sourceRange.end + " (end exclusive).", "detailmeta"));
  if (finding.table) appendTable(body, finding.table);
  if (finding.tables?.length) {
    body.append(el("h3", "Related rows in the original publication"));
    finding.tables.forEach(t => appendTable(body, t));
  }
  if (finding.candidate_tables?.length) {
    body.append(el("h3","Related rows for pharmacist inspection"));
    finding.candidate_tables.forEach(t => appendTable(body,t));
  }
  body.append(link("Read the original publication ↗", pmcURL(brief.pmcid, finding.anchor)));
}
function card(f) {
  const human = f.reviewed_result;
  const conclusion = human
    ? (human === "needs pharmacist review" ? "Pharmacist referred for further review" : "Pharmacist finding: " + human)
    : (f.review ? "Needs pharmacist review" : "Agent finding: " + f.label);
  // CDS Hooks indicator levels: an agent answer is information, a referral a warning.
  const kind = human === "needs pharmacist review" || (!human && f.review) ? "warning" : human ? "ok" : "info";
  const node = el("section", undefined, "card is-" + kind);
  const verdict = el("p", undefined, "finding is-" + kind);
  verdict.append(icon(kind), conclusion);
  node.append(el("p", [f.category, "Prompt " + f.prompt_id].filter(Boolean).join(" · "), "meta"),
    el("h3", f.outcome), verdict);
  if (f.metric) node.append(el("p", f.metric, "metric"));
  const selectedCitation = f.reviewed_citation || f.citation;
  if (selectedCitation?.kind === "table") node.append(el("p", "Pharmacist-selected table row · " + selectedCitation.table.label + " · " + selectedCitation.table.row, "detailmeta"));
  else if (selectedCitation?.start !== undefined) node.append(el("p", (f.reviewed_citation ? "Pharmacist-selected source" : f.section || "Trial report") + " · source characters " +
    selectedCitation.start + "–" + selectedCitation.end, "detailmeta"));
  if (f.columns) {
    const values = el("div", undefined, "values");
    for (const c of f.columns) {
      const group = c.headings.find(x => x.includes("(n"));
      const value = el("div", undefined, "value");
      value.append(el("small", group), el("span", c.value + (c.headings.includes("%") ? "%" : ""), "number"));
      values.append(value);
    }
    node.append(values);
  }
  const inspectable = f.context || f.candidate_context || f.reviewed_citation || f.table || f.tables?.length || f.candidate_tables?.length;
  if ((f.review && !human) || !inspectable)
    node.append(el("p", f.reason || "The agent could not verify this outcome against the selected trial.", "metric"));
  const actions = el("div", undefined, "card-actions");
  if (inspectable) {
    const open = el("button", "Inspect supporting evidence →", "inspect");
    open.onclick = () => source(f); actions.append(open);
  }
  if (f.trace) {
    const trace = el("button", "How the agent decided →", "inspect");
    trace.onclick = () => renderTrace(modal("Decision trace", f.outcome, true), f.trace,
      {intervention: state.report.intervention, comparator: state.report.comparator});
    actions.append(trace);
  }
  if (actions.childElementCount) node.append(actions);
  return node;
}
const labelOptions = [
  ["significantly increased","Significantly increased"],
  ["significantly decreased","Significantly decreased"],
  ["no significant difference","No significant difference"],
  ["needs pharmacist review","Needs pharmacist review"]
];
function renderReviewForm(brief) {
  byId("review-panel").hidden = true;
  byId("review-log").hidden = true;
  byId("review-decisions").replaceChildren();
  for (const f of brief.findings) {
    const field = el("fieldset",undefined,"review-item");
    field.append(el("legend",f.outcome));
    const label = el("label","Pharmacist assessment");
    const select = document.createElement("select"); select.dataset.prompt = f.prompt_id;
    for (const [value,name] of labelOptions) select.add(new Option(name,value));
    select.value = f.reviewed_result || (f.review ? "needs pharmacist review" : f.label);
    label.append(select); field.append(label);
    const quote = el("label","Supporting text from the paper");
    const area = document.createElement("textarea"); area.rows=4; area.maxLength=6000;
    area.dataset.quote = f.prompt_id;
    area.value = f.reviewed_citation?.text || f.citation?.text || "";
    area.placeholder = "Paste the exact sentence or report the review decision.";
    quote.append(area); field.append(quote);
    const offsetLabel=el("label","Source character offset");
    const offset=document.createElement("input");offset.type="number";offset.min="0";
    offset.dataset.start=f.prompt_id;
    offset.value=f.reviewed_citation?.start ?? f.citation?.start ?? f.candidate_citation?.start ?? "";
    offsetLabel.append(offset);field.append(offsetLabel);
    const availableTables = [...(f.tables || []), ...(f.candidate_tables || []), ...(f.table ? [f.table] : [])];
    const distinctTables = [...new Map(availableTables.map(table => [JSON.stringify(table),table])).values()];
    const tableLabel=el("label","Supporting row from a publication table");
    const tableSelect=document.createElement("select");tableSelect.dataset.table=f.prompt_id;
    tableSelect.add(new Option("Use exact source text above", ""));
    for (const table of distinctTables) {
      const groups = [...new Set(table.columns.flatMap(column => column.headings.filter(x => /\bN\s*=/i.test(x))))];
      const description = [table.label,table.row,groups.join(" / ")].filter(Boolean).join(" · ");
      tableSelect.add(new Option(description,JSON.stringify(table)));
    }
    if (f.reviewed_citation?.kind === "table") tableSelect.value=JSON.stringify(f.reviewed_citation.table);
    tableLabel.append(tableSelect);field.append(tableLabel);
    field.append(el("p", f.citation ? "Suggested citation selected by the agent. Check it against the original paper." :
      "The agent did not verify a supporting passage. Review the article before selecting a result.", "detailmeta"));
    if (f.reviewed_result) field.append(el("p","Previously saved as " + f.reviewed_result + ". The source quote is ready for amendment.","detailmeta"));
    byId("review-decisions").append(field);
  }
  byId("review-status").textContent = "";
}
function render(brief, paper) {
  state.report = brief;
  byId("brief").hidden = false;
  byId("title").textContent = brief.title || paper.title;
  const split = ({train:"Training", validation:"Validation", test:"Test"}[brief.split || paper.split]);
  byId("article-meta").textContent = brief.pmcid + "  /  " + (split ? split + " article" : "Imported open trial");
  byId("comparison").textContent = brief.intervention + " versus " + brief.comparator;
  byId("original").href = pmcURL(brief.pmcid);
  byId("mode-note").textContent = brief.mode === "Publication walkthrough"
    ? "Publication reading guide · Curated source reading from a training article"
    : (state.mode === "walk" ? "Live agent · Training-split walkthrough" : "Agent output") + " · Biomedical encoder, arm-aware direction reader and calibrated verification";
  byId("cards").replaceChildren(...brief.findings.map(card));
  byId("review-panel").dataset.draft = brief.draft || "";
  byId("open-review").hidden = !brief.draft;
  renderReviewForm(brief);
}
function options(id, entries, preferred) {
  const select = byId(id);
  select.replaceChildren(...entries.map(([value, name]) => new Option(name, value)));
  if (entries.some(([value]) => value === preferred)) select.value = preferred;
}
function paper() { return state.papers.find(x => x.pmcid === byId("paper").value); }
function comparison() { return paper().comparisons[Number(byId("arms").value)]; }
function invalidate() { state.version++; byId("brief").hidden = true; byId("generate").disabled = false; status(); }
function changePaper() {
  invalidate();
  const drugs = [...new Set(paper().comparisons.map(x => x.intervention))];
  options("drug", drugs.map(x => [x, x]), "Duloxetine");
  changeDrug();
}
function changeDrug() {
  invalidate();
  const available = paper().comparisons.map((x,i) => [String(i), x])
    .filter(([,x]) => x.intervention === byId("drug").value);
  options("arms", available.map(([i,x]) => [i, x.comparator]));
  changeArms();
}
function changeArms() {
  invalidate();
  const q = comparison().outcomes.map(x => [x.prompt_id, x.outcome]);
  options("first", q, "10936"); changeFirst();
}
function changeFirst() {
  invalidate();
  const q = comparison().outcomes.filter(x => x.prompt_id !== byId("first").value).map(x => [x.prompt_id, x.outcome]);
  options("second", q, q.some(x => x[0] === "10941") ? "10941" : byId("second").value);
}
async function switchMode(name) {
  state.mode = name;
  const version = ++state.version;
  pressed(name, name === "walk" ? "live" : "walk");
  byId("pickers").hidden = true; byId("brief").hidden = true;
  status(name === "walk" ? "Opening the publication…" : "Loading trial reports…");
  try {
    if (name === "walk") {
      const data = await api("walkthrough");
      if (version === state.version) { render(data, data); status(); }
    } else {
      if (!state.papers.length) state.papers = await api("catalogue");
      if (version !== state.version) return;
      if (!state.papers.length) { status("Prepare the Evidence Inference dataset to enable the live agent. The publication walkthrough is available."); return; }
      options("paper", state.papers.map(p => [p.pmcid, p.title + " · " + p.pmcid]), "PMC4015540");
    byId("pickers").hidden = false; changePaper(); setSource("dataset");
    }
  } catch (e) { if (version === state.version) status(e.message); }
}
byId("generate").onclick = async () => {
  const version = ++state.version;
  const query = new URLSearchParams({first: byId("first").value, second: byId("second").value});
  byId("generate").disabled = true; byId("brief").hidden = true; status("Retrieving and checking both findings…");
  try {
    const result = await api("brief?" + query);
    if (version === state.version) { render(result, paper()); status(); }
  } catch (e) { if (version === state.version) status(e.message); }
  finally { if (version === state.version) byId("generate").disabled = false; }
};
function setSource(name) {
  const dataset = name === "dataset";
  byId("dataset-fields").hidden = !dataset;
  byId("import-fields").hidden = dataset;
  pressed(dataset ? "dataset-source" : "import-source", dataset ? "import-source" : "dataset-source");
  if (!dataset) status();
}
byId("dataset-source").onclick = () => setSource("dataset");
byId("import-source").onclick = () => setSource("import");
byId("import-form").onsubmit = async event => {
  event.preventDefault(); state.imported = null; byId("custom-fields").hidden = true;
  byId("import-status").textContent = "Checking the publication index and loading the open full text…";
  try {
    state.imported = await api("trial?pmcid=" + encodeURIComponent(byId("pmcid").value.trim()));
    byId("import-title").textContent = state.imported.title + " · " + state.imported.pub_types.join(", ");
    byId("import-status").textContent = "Open randomized controlled trial loaded. Enter the comparison and two trial outcomes.";
    byId("custom-fields").hidden = false;
    byId("original").href = state.imported.url;
    byId("custom-drug").value = ""; byId("custom-comparator").value = "";
    byId("outcome-one").value = ""; byId("outcome-two").value = "";
  } catch(e) { byId("import-status").textContent = e.message; }
};
byId("custom-generate").onclick = async () => {
  if (!state.imported) return;
  const button = byId("custom-generate"); button.disabled = true;
  status("Retrieving and checking the two outcomes in the full trial text…");
  const payload = {pmcid:state.imported.pmcid, intervention:byId("custom-drug").value,
    comparator:byId("custom-comparator").value, outcomes:[byId("outcome-one").value,byId("outcome-two").value]};
  try {
    const brief = await post("custom-brief", payload);
    state.mode = "live"; render(brief, brief); status();
  } catch(e) { byId("import-status").textContent=e.message; status(); }
  finally {button.disabled=false;}
};
byId("open-review").onclick = () => {
  byId("review-panel").hidden=false; byId("open-review").hidden=true;
  byId("close-review").hidden=false; byId("review-log").hidden=true;
  byId("review-panel").scrollIntoView({behavior:"smooth",block:"start"});
};
byId("close-review").onclick = () => {
  byId("review-panel").hidden=true; byId("open-review").hidden=false; byId("close-review").hidden=true;
};
byId("save-review").onclick = async () => {
  const button=byId("save-review"), decisions=[];
  for (const select of byId("review-decisions").querySelectorAll("select[data-prompt]")) {
    const promptId=select.dataset.prompt;
    const quote=byId("review-decisions").querySelector(
      'textarea[data-quote="'+CSS.escape(promptId)+'"]');
    const offsetInput=byId("review-decisions").querySelector(
      'input[data-start="'+CSS.escape(promptId)+'"]');
    const tableSelect=byId("review-decisions").querySelector(
      'select[data-table="'+CSS.escape(promptId)+'"]');
    const offset=offsetInput.value.trim();
    decisions.push({prompt_id:promptId,label:select.value,quote:quote.value,
      start:offset ? Number(offset) : null,
      table:tableSelect?.value ? JSON.parse(tableSelect.value) : null});
  }
  button.disabled=true; byId("review-status").textContent="Verifying exact source text and saving on this workstation…";
  try {
    const result=await post("review",{draft:byId("review-panel").dataset.draft,
      reviewer:byId("reviewer-name").value,decisions});
    for (const reviewed of result.findings) {
      const finding=state.report.findings.find(f=>f.prompt_id===reviewed.prompt_id);
      finding.reviewed_result=reviewed.reviewed_result;
      finding.review_decision=reviewed.decision;
      finding.reviewed_citation=reviewed.reviewed_citation;
    }
    byId("cards").replaceChildren(...state.report.findings.map(card));
    byId("draft-notice").textContent="Pharmacist review saved by " + result.reviewer + " · " + result.reviewed_at +
      ". The interpretation remains limited to this trial report.";
    byId("review-status").textContent="Saved pharmacist review " + result.id.slice(0,12) + " · " +
      result.reviewed_at + " · " + result.findings.map(f=>f.decision).join(", ");
    byId("review-status").append(el("button","Download review record"));
    byId("review-status").lastChild.onclick=()=>downloadJson(result,"outcomecheck-review-"+result.id.slice(0,12)+".json");
  } catch(e) {byId("review-status").textContent=e.message;}
  finally {button.disabled=false;}
};
function downloadJson(value,name) {
  const href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}));
  const a=el("a","Download JSON"); a.href=href; a.download=name; a.click();
  setTimeout(()=>URL.revokeObjectURL(href),2000);
}
byId("review-log-toggle").onclick=async()=>{
  const panel=byId("review-log"); panel.hidden=false; panel.replaceChildren(el("h3","Saved reviews"));
  try {
    const records=await api("reviews");
    if(!records.length){panel.append(el("p","No pharmacist reviews have been saved yet.","detailmeta"));return;}
    const table=el("table"), head=table.createTHead().insertRow();
    ["Date","Trial","Reviewer",""].forEach(x=>head.append(el("th",x)));
    const body=table.createTBody();
    for(const record of records){
      const row=body.insertRow();
      [record.reviewed_at,record.title,record.reviewer].forEach(x=>row.insertCell().textContent=x);
      const action=el("button","Open"); action.onclick=async()=>{
        try{
          const full=await api("review?id="+encodeURIComponent(record.id));
          const text=JSON.stringify(full,null,2);
          const area=el("pre",text,"context"); panel.append(area);
          panel.append(el("button","Download record")).lastChild.onclick=()=>downloadJson(full,"outcomecheck-review-"+full.id.slice(0,12)+".json");
        }catch(e){panel.append(el("p",e.message));}
      };
      row.insertCell().append(action);
    }
    panel.append(table);
  }catch(e){panel.append(el("p",e.message));}
};
byId("print-brief").onclick=()=>window.print();
byId("show-abstract").onclick = async () => {
  const body = modal("Abstract", "Outcome highlighting");
  try {
    const result = await api("abstract?pmcid=" + encodeURIComponent(state.report.pmcid));
    body.append(el("p", result.enabled ? "Highlighted terms are predictions from the EBM-NLP outcome tagger." : "Train the EBM-NLP tagger to enable highlighting.", "detailmeta"));
    let offset = 0;
    const p = el("p", undefined, "context");
    for (const [start, end] of result.spans) {
      p.append(result.text.slice(offset,start), el("mark", result.text.slice(start,end))); offset = end;
    }
    p.append(result.text.slice(offset) || (result.text ? "" : "No abstract text available.")); body.append(p);
  } catch (e) { body.append(el("p", e.message)); }
};
function renderReport(markdown, primary, cohort) {
  const target = byId("report"); target.replaceChildren();
  if (primary) {
    const summary = el("section", undefined, "primary-summary");
    summary.append(el("p","Primary endpoint","overline"), el("h2","Both findings correct, with supporting evidence"),
      el("p", cohort.pairs + " outcome pairs across " + cohort.paired_articles + " unseen articles. Scores below use matched answer coverage.", "detailmeta"));
    const list = el("div", undefined, "score-grid");
    for (const [id, name] of [["baseline","BM25 + logistic regression"],["encoder","Biomedical encoder"],["verified","Encoder + verification"]]) {
      const s = primary[id];
      const part = el("div", undefined, "score");
      part.append(el("small", name),el("strong",(100*s.both_correct/s.pairs).toFixed(2) + "%"),
        el("span",s.both_correct + " of " + s.pairs + " pairs"));
      list.append(part);
    }
    summary.append(list); target.append(summary);
  }
  let table;
  for (const raw of markdown.split(/\r?\n/)) {
    const line = raw.trim(); if (!line) continue;
    if (line.startsWith("|")) {
      const parts = line.slice(1,-1).split("|").map(s => s.trim());
      if (parts.every(s => /^:?-+:?$/.test(s))) continue;
      const first = !table;
      if (first) { const wrap = el("div", undefined,"tablewrap"); table = el("table"); wrap.append(table); target.append(wrap); }
      const row = table.insertRow();
      for (const part of parts) row.append(el(first ? "th" : "td", part)); continue;
    }
    table = null;
    const heading = /^(#{1,3})\s+/.exec(line);
    const node = el(heading ? (heading[1].length === 3 ? "h3" : "h2") : "p");
    const text = line.replace(/^#{1,3}\s+/, "").replaceAll("**", "");
    // Render publication links without inserting remote markup into the reader.
    let i = 0;
    for (const m of text.matchAll(/\[([^\]]+)\]\(([^)]+)\)/g)) {
      node.append(text.slice(i, m.index));
      node.append(m[2].startsWith("https://") ? link(m[1], m[2]) : document.createTextNode(m[1]));
      i = m.index + m[0].length;
    }
    node.append(text.slice(i)); target.append(node);
  }
}
async function report(name) {
  const version = ++state.reportVersion;
  pressed(name, name === "performance" ? "errors" : "performance");
  byId("report").textContent = "Opening report…";
  try { const data = await api("report?view=" + name); if (version === state.reportVersion) renderReport(data.text, data.primary, data.test); }
  catch(e) { if (version === state.reportVersion) byId("report").textContent = e.message; }
}
/* Decision trace: the five steps behind one verified finding, concise first, detail below. */
const labelName = value => (labelOptions.find(([v]) => v === value) || [value, value || "No reading"])[1];
const STEP_NAMES = ["Search the report", "Choose a sentence", "Check the evidence", "Read the direction", "Decide"];
function words(text, marks) {
  // Highlight arm and outcome words in a passage, matching the reader's own word lists.
  const node = el("p", undefined, "quote");
  for (const part of text.split(/([\p{L}\p{N}]+)/u)) {
    const key = part.toLowerCase(), cls = marks.find(([set]) => set.has(key) || set.has(key.replace(/s$/, "")));
    node.append(cls ? el("span", part, cls[1]) : part);
  }
  return node;
}
function stepSection(number, title, lede) {
  const section = el("section", undefined, "step"), heading = el("h3");
  heading.append(el("span", String(number), "step-no"), title);
  section.append(heading, el("p", lede, "lede"));
  return section;
}
function renderTrace(body, trace, arms, bench) {
  const d = trace.decision, search = trace.search, reading = trace.reading;
  const chosen = search.candidates.find(c => c.chosen);
  const failed = trace.checks.find(c => !c.passed);
  const group = d.group === "null" ? "no-difference findings" : "increased or decreased findings";
  body.append(el("p", arms.intervention + " versus " + arms.comparator, "detailmeta"));
  if (bench) renderComparison(body, bench);
  const verdict = el("div", undefined, "verdict is-" + (d.answered ? "info" : "warning"));
  const text = el("div");
  let detail;
  if (d.answered) detail = "Probability " + percent(d.probability) + " reached the " + percent(d.threshold) + " threshold for " + group + ". Check the cited sentence before use.";
  else if (d.stopped_at === "search") detail = "No sentence in the report matched the outcome.";
  else if (d.stopped_at === "checks") detail = "Evidence check failed: " + d.failed_check + ". " + d.reason;
  else if (d.stopped_at === "threshold") detail = "Read as " + labelName(d.label).toLowerCase() + " with probability " + percent(d.probability) +
    ", below the " + (d.threshold == null ? "required" : percent(d.threshold)) + " threshold calibrated on validation for " + group + ".";
  else detail = d.reason;
  text.append(el("strong", d.answered ? "Answered: " + labelName(d.label) : "Referred to a pharmacist"), el("p", detail));
  verdict.append(icon(d.answered ? "info" : "warning"), text);
  body.append(verdict);

  const states = [
    chosen ? ["ok", search.kept + " of " + search.sentences + " sentences"] : ["critical", "Nothing matched"],
    chosen ? ["ok", "#" + chosen.rank + " · " + percent(chosen.relevance) + " relevance"] : ["neutral", "Not reached"],
    !chosen ? ["neutral", "Not reached"] : failed ? ["critical", "Failed: " + failed.name] : ["ok", trace.checks.length + " of " + trace.checks.length + " passed"],
    reading ? ["info", labelName(reading.label) + " · " + percent(d.probability)] : ["neutral", "Not reached"],
    d.answered ? ["ok", "Answered"] : ["warning", "Referred"],
  ];
  const stepper = el("ol", undefined, "stepper");
  stepper.setAttribute("aria-label", "Decision steps");
  states.forEach(([kind, note], i) => {
    const item = el("li", undefined, "is-" + kind), label = el("div");
    label.append(el("strong", (i + 1) + " " + STEP_NAMES[i]), note);
    item.append(icon(kind), label); stepper.append(item);
  });
  body.append(stepper);

  const one = stepSection(1, STEP_NAMES[0], "The agent split the report into " + search.sentences +
    " sentences and ranked them by how often they use the outcome and arm words (BM25). It kept the best " + search.kept + ".");
  const chips = el("ul", undefined, "chips");
  chips.setAttribute("aria-label", "Search words and weights");
  for (const t of search.terms) chips.append(el("li", t.word + " ×" + t.weight, "chip"));
  one.append(chips);
  if (search.candidates.length) {
    const top = Math.max(...search.candidates.map(c => c.bm25));
    const table = el("table"), head = table.createTHead().insertRow();
    for (const [name, cls] of [["#", "num"], ["Sentence", ""], ["Search score", ""], ["Encoder relevance", ""]]) head.append(el("th", name, cls));
    const rows = table.createTBody();
    for (const c of search.candidates) {
      const tr = rows.insertRow(); if (c.chosen) tr.className = "is-chosen";
      tr.insertCell().append(c.chosen ? badge("Chosen", "ok") : String(c.rank));
      const sentence = tr.insertCell(); sentence.className = "sentence";
      sentence.append(c.text, el("small", (c.section || "Untitled section") + " · encoder reads " + labelName(c.encoder_label).toLowerCase()));
      const score = tr.insertCell(); score.className = "barcell num"; score.append(c.bm25.toFixed(1), hbar(c.bm25 / top));
      const share = tr.insertCell(); share.className = "barcell num"; share.append(percent(c.relevance), hbar(c.relevance, "brand"));
    }
    const wrap = el("div", undefined, "tablewrap"); wrap.append(table); one.append(wrap);
  }
  body.append(one);
  if (!chosen) return;

  const two = stepSection(2, STEP_NAMES[1], "The biomedical encoder scored each candidate for how likely it reports this outcome. Sentence #" +
    chosen.rank + " got " + percent(chosen.relevance) + " of the relevance across the " + search.kept + " candidates, so the agent took it as the evidence.");
  const found = new Set((trace.checks[1]?.found || []).map(w => w.toLowerCase()));
  const marks = reading?.arms ? [[new Set(reading.arms.intervention), "mark-i"], [new Set(reading.arms.comparator), "mark-c"], [found, "mark-o"]] : [[found, "mark-o"]];
  two.append(words(chosen.text, marks), el("p", "Highlighted: intervention words, comparator words and outcome words.", "detailmeta"));
  body.append(two);

  const three = stepSection(3, STEP_NAMES[2], failed
    ? "The agent stops at the first failed check. The checks after it are shown for information."
    : "All four checks passed: the sentence is a result about this outcome, not the paired one.");
  const list = el("ul", undefined, "checks");
  let stopped = false;
  for (const c of trace.checks) {
    const kind = c.passed ? "ok" : "critical";
    const item = el("li", undefined, "is-" + kind + (stopped ? " is-skipped" : ""));
    item.append(icon(kind), el("strong", c.name + (c.passed ? " · passed" : " · failed")), el("p", c.detail));
    if (c.missing?.length) item.append(el("p", "Outcome words not in the sentence: " + c.missing.join(", ")));
    if (!c.passed) { item.append(el("p", c.reason)); stopped = true; }
    list.append(item);
  }
  three.append(list); body.append(three);

  if (reading?.tokens) {
    const p = reading.probabilities, averaged = reading.averaged_with_encoder;
    const four = stepSection(4, STEP_NAMES[3], "The reader replaces each treatment arm's words with a placeholder and each P value with its significance, then a " +
      "linear model weighs the remaining words." + (averaged ? " Its probabilities are averaged with the encoder's." : ""));
    const tokens = el("p", undefined, "tokens");
    tokens.setAttribute("aria-label", "The sentence as the reader sees it");
    const TOK = {xxinterv: ["intervention", "tok-i"], xxcompar: ["comparator", "tok-c"], xxoutcome: ["outcome", "tok-o"],
      xxpsig: ["P < 0.05", "tok-p"], xxpns: ["P ≥ 0.05", "tok-p"], xxpother: ["P value", "tok-p"]};
    for (const t of reading.tokens) tokens.append(TOK[t] ? el("span", TOK[t][0], TOK[t][1]) : el("span", t));
    four.append(el("h4", "What the reader sees"), tokens);
    if (reading.arms.short_forms.length) four.append(el("p", "Short forms the paper defines for an arm: " + reading.arms.short_forms.join(", "), "detailmeta"));
    const table = el("table"), head = table.createTHead().insertRow();
    const columns = [["reader", "Reader"], ["encoder", "Encoder"], ["agent", averaged ? "Agent (average)" : "Agent"]].filter(([k]) => p[k] && (k !== "encoder" || averaged));
    head.append(el("th", "Result"));
    for (const [, name] of columns) head.append(el("th", name));
    const rows = table.createTBody();
    for (const [value, name] of labelOptions.slice(0, 3)) {
      const tr = rows.insertRow(), cell = tr.insertCell();
      cell.append(value === reading.label ? el("strong", name) : name);
      for (const [k] of columns) { const c = tr.insertCell(); c.className = "barcell num"; c.append(percent(p[k][value]), hbar(p[k][value], k === "agent" ? "info" : "")); }
    }
    const wrap = el("div", undefined, "tablewrap"); wrap.append(table);
    four.append(el("h4", "Probability of each result"), wrap);
    const all = [...reading.toward, ...reading.against], scale = Math.max(...all.map(f => Math.abs(f.weight)), 1e-9);
    const split = el("div", undefined, "split");
    for (const [title, items, kind] of [["Toward " + labelName(reading.label).toLowerCase(), reading.toward, "ok"], ["Away from it", reading.against, "critical"]]) {
      const column = el("div"), ul = el("ul", undefined, "contrib");
      column.append(el("h4", title));
      if (!items.length) ul.append(el("li", "None", "detailmeta"));
      for (const f of items) { const li = el("li"); li.append(f.text + " ", el("small", f.kind + " · " + f.weight.toFixed(3)), hbar(Math.abs(f.weight) / scale, kind)); ul.append(li); }
      column.append(ul); split.append(column);
    }
    four.append(el("h4", "Words that moved the reader"), split,
      el("p", "Exact for this linear reader: each value is the word's TF-IDF weight in the sentence times its model weight for this result. " +
        reading.features_used + " features of the sentence were in the reader's vocabulary." + (reading.symmetric ? " Shown for the direct reading; the reader also reads the arms swapped." : ""), "detailmeta"));
    body.append(four);
  }

  const five = stepSection(5, STEP_NAMES[4], failed
    ? "The evidence check failed, so the probability was not used: the finding goes to a pharmacist."
    : "Answers need a probability at or above the threshold calibrated on validation for " + group + ". Otherwise the finding goes to a pharmacist.");
  if (d.threshold != null && d.probability != null) {
    const meter = el("div", undefined, "meter"), track = el("div", undefined, "meter-track"), fill = el("div", undefined, "meter-fill is-" + (d.answered ? "ok" : "warning"));
    meter.setAttribute("role", "img");
    meter.setAttribute("aria-label", "Probability " + percent(d.probability) + " against threshold " + percent(d.threshold));
    fill.style.width = percent(d.probability, 1); track.append(fill);
    const mark = el("div", undefined, "meter-mark"); mark.style.left = percent(d.threshold, 1); mark.append(el("span", "Threshold " + percent(d.threshold)));
    meter.append(track, mark);
    const scale = el("div", undefined, "meter-scale");
    scale.append(el("span", "0%"), el("strong", "Probability " + percent(d.probability)), el("span", "100%"));
    five.append(meter, scale);
  }
  five.append(el("p", d.reason, "detailmeta"));
  body.append(five);
}

/* Test bench: saved validation answers beside expert annotations; any row opens a live trace. */
const STATUS = {
  "correct": ["Correct", "ok", "✓"],
  "right result, other evidence": ["Right result, other sentence", "warning", "!"],
  "wrong result": ["Wrong result", "critical", "✕"],
  "reversed": ["Reversed direction", "critical", "⇄"],
  "referred, reading wrong": ["Referred, reading was wrong", "info", "↪"],
  "referred, reading right": ["Referred, reading was right", "neutral", "↪"],
  "referred, nothing found": ["Referred, no sentence found", "neutral", "↪"],
};
const FILTERS = {all: () => true, errors: s => ["wrong result", "reversed", "right result, other evidence"].includes(s),
  referred: s => s.startsWith("referred"), correct: s => s === "correct"};
const statusBadge = status => badge(...(STATUS[status] || [status, "neutral", "–"]));
function renderComparison(body, bench) {
  const {item, expert, citation} = bench;
  if (!bench.matches_saved) body.append(el("p", "This run differs from the saved validation prediction. Run inference on the validation split again before relying on the bench.", "notice is-critical"));
  const grid = el("div", undefined, "compare");
  const left = el("section"), right = el("section");
  left.append(el("h3", "Expert annotation"), el("p", labelName(expert.label), "verdict-text"));
  for (const e of expert.evidence) left.append(el("p", e.text, "quote"));
  right.append(el("h3", "Agent"), statusBadge(item.status));
  right.append(el("p", item.agent ? labelName(item.agent) : "Referred to a pharmacist" + (item.reading ? " · read as " + labelName(item.reading).toLowerCase() : "")));
  if (citation) {
    right.append(el("p", citation.text, "quote"));
    const match = el("p", undefined, "finding is-" + (citation.match ? "ok" : "warning"));
    match.append(icon(citation.match ? "ok" : "warning"), citation.match ? "Cited sentence matches the expert evidence" : "Cited sentence differs from the expert evidence");
    right.append(match);
  }
  grid.append(left, right); body.append(grid);
}
function benchRows() {
  const b = state.bench, query = b.query.trim().toLowerCase();
  return b.data.rows.filter(r => FILTERS[b.filter](r.status) && (!query ||
    [r.outcome, r.intervention, r.comparator, r.title, r.pmcid].some(v => v.toLowerCase().includes(query))));
}
function renderBench() {
  const b = state.bench, rows = benchRows(), body = byId("bench-rows");
  body.replaceChildren();
  for (const r of rows.slice(0, b.shown)) {
    const tr = body.insertRow();
    tr.insertCell().append(statusBadge(r.status));
    const outcome = tr.insertCell(); outcome.className = "outcome";
    outcome.append(r.outcome, el("small", r.intervention + " versus " + r.comparator), el("small", r.title + " · " + r.pmcid));
    tr.insertCell().textContent = labelName(r.expert);
    const agentCell = tr.insertCell();
    agentCell.append(r.agent ? labelName(r.agent) : "Referred");
    if (!r.agent && r.reading) agentCell.append(el("small", "read as " + labelName(r.reading).toLowerCase(), "detailmeta"));
    const evidence = tr.insertCell();
    evidence.append(r.evidence_match == null ? "–" : badge(r.evidence_match ? "Matches" : "Other sentence", r.evidence_match ? "ok" : "warning"));
    const open = el("button", "Trace →", "inspect");
    open.setAttribute("aria-label", "Open the decision trace for " + r.outcome);
    open.onclick = () => openBenchTrace(r);
    tr.insertCell().append(open);
  }
  byId("bench-count").textContent = "Showing " + Math.min(b.shown, rows.length) + " of " + rows.length + " outcomes";
  byId("bench-more").hidden = rows.length <= b.shown;
}
function renderKpis(s, rows) {
  const referred = rows.filter(r => r.review).length, caught = s.statuses["referred, reading wrong"] || 0;
  const tiles = [["Outcomes checked", String(s.outcomes), "both outcomes of " + s.pairs + " pairs, from " + s.articles + " articles"],
    ["Answered", percent(s.answered / s.outcomes, 1), s.answered + " of " + s.outcomes + "; the rest referred"],
    ["Answers with the expert's result", percent(s.answered_correct_result / Math.max(1, s.answered), 1), s.answered_correct_result + " of " + s.answered + " answers"],
    ["Referrals that caught a wrong reading", String(caught), "of " + referred + " referrals"]];
  byId("bench-kpis").replaceChildren(...tiles.map(([name, value, note]) => {
    const tile = el("div", undefined, "score"); tile.append(el("small", name), el("strong", value), el("span", note)); return tile;
  }));
}
async function openBench() {
  if (state.bench) return;
  const version = ++state.benchVersion, line = byId("bench-status");
  line.hidden = false; line.textContent = "Loading the validation outcomes…";
  try {
    const data = await api("bench");
    if (version !== state.benchVersion) return;
    state.bench = {data, filter: "all", query: "", shown: 50};
    byId("bench-stale").hidden = !data.stale;
    renderKpis(data.summary, data.rows);
    byId("bench-list").hidden = false; line.hidden = true;
    renderBench();
  } catch (e) { if (version === state.benchVersion) line.textContent = e.message; }
}
async function openBenchTrace(item) {
  const version = ++state.traceVersion;
  const body = modal("Test bench · validation outcome " + item.prompt_id + ", paired with " + item.other_prompt_id, item.outcome, true);
  const line = el("p", "Running the agent on this outcome again…", "detailmeta");
  line.setAttribute("role", "status"); body.append(line);
  try {
    const result = await api("bench-trace?" + new URLSearchParams({prompt: item.prompt_id, other: item.other_prompt_id}));
    if (version !== state.traceVersion) return;
    line.remove();
    renderTrace(body, result.trace, item, result);
  } catch (e) { if (version === state.traceVersion) line.textContent = e.message; }
}
byId("bench-filter").onclick = event => {
  const button = event.target.closest("button[data-filter]");
  if (!button || !state.bench) return;
  for (const b of byId("bench-filter").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === button));
  state.bench.filter = button.dataset.filter; state.bench.shown = 50; renderBench();
};
byId("bench-query").oninput = () => { if (!state.bench) return; state.bench.query = byId("bench-query").value; state.bench.shown = 50; renderBench(); };
byId("bench-more").onclick = () => { state.bench.shown += 50; renderBench(); };

const VIEWS = {reader: "nav-reader", bench: "nav-bench", evaluation: "nav-eval"};
function showView(name) {
  for (const [view, nav] of Object.entries(VIEWS)) {
    byId(nav).setAttribute("aria-pressed", String(view === name));
    byId(view).hidden = view !== name;
  }
}
byId("walk").onclick = () => switchMode("walk"); byId("live").onclick = () => switchMode("live");
byId("paper").onchange = changePaper; byId("drug").onchange = changeDrug; byId("arms").onchange = changeArms;
byId("first").onchange = changeFirst; byId("second").onchange = invalidate;
byId("close").onclick = () => byId("detail").close();
byId("nav-eval").onclick = () => { showView("evaluation"); report("performance"); };
byId("nav-reader").onclick = () => showView("reader");
byId("nav-bench").onclick = () => { showView("bench"); openBench(); };
byId("performance").onclick = () => report("performance"); byId("errors").onclick = () => report("errors");
switchMode("walk");
