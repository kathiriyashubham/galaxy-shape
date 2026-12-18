// Sends one image, several images or a sample galaxy to the API and shows the result.
(() => {
  const $ = (id) => document.getElementById(id);
  const upload = $("upload");
  const dropzone = $("dropzone");
  const sampleButtons = document.querySelectorAll(".sample");
  const maxBatch = Number(upload.dataset.maxBatch);

  const show = (id, visible) => { $(id).hidden = !visible; };
  const percent = (p) => (p * 100).toFixed(1) + "%";

  function setPressed(button) {
    sampleButtons.forEach((b) => b.setAttribute("aria-pressed", b === button ? "true" : "false"));
  }

  function renderResult(data, imageUrl, fromBatch) {
    const top = data.top[0];
    $("preview").src = imageUrl;
    $("top-class").textContent = top.name;
    $("top-pct").textContent = percent(top.probability) + " confidence";

    const hasTruth = typeof data.true_label === "string";
    show("true-row", hasTruth);
    show("verdict", hasTruth);
    if (hasTruth) {
      const right = data.true_label === top.name;
      $("true-label").textContent = data.true_label;
      $("verdict").textContent = right ? "Matches the label" : "Does not match the label";
      $("verdict").className = "verdict " + (right ? "right" : "wrong");
    }

    const bars = $("bars");
    bars.replaceChildren(...data.top.map((row, i) => {
      const item = document.createElement("li");
      const label = document.createElement("div");
      label.className = "bar-label";
      const name = document.createElement("span");
      name.textContent = row.name;
      const value = document.createElement("span");
      value.className = "num muted";
      value.textContent = percent(row.probability);
      label.append(name, value);
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill" + (i === 0 ? "" : " alt");
      fill.style.width = Math.max(row.probability * 100, 1.5).toFixed(1) + "%";
      track.append(fill);
      item.append(label, track);
      return item;
    }));

    show("warning", Boolean(data.warning));
    $("warning-text").textContent = data.warning || "";
    show("back", fromBatch);
    show("batch", false);
    show("result", true);
  }

  function thumbnail(item) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "thumb";
    const top = item.top[0];
    button.setAttribute("aria-label", `${item.filename}: ${top.name}, ${percent(top.probability)}`);
    const img = document.createElement("img");
    img.src = item.url;
    img.alt = "";
    const pct = document.createElement("span");
    pct.className = "thumb-pct";
    pct.textContent = percent(top.probability);
    if (item.warning) {
      const flag = document.createElement("span");
      flag.className = "thumb-flag";
      flag.textContent = "⚠";
      flag.title = "Known weak spot: open for details";
      pct.append(flag);
    }
    const name = document.createElement("span");
    name.className = "thumb-name";
    name.textContent = item.filename;
    button.append(img, pct, name);
    button.addEventListener("click", () => renderResult(item, item.url, true));
    const li = document.createElement("li");
    li.append(button);
    return li;
  }

  function renderBatch(data, urls) {
    const items = data.results.map((r, i) => ({ ...r, url: urls[i] }));
    const ok = items.filter((r) => r.top);
    const failed = items.filter((r) => r.error);
    const groups = Object.entries(data.counts)
      .filter(([, n]) => n > 0)
      .sort((a, b) => b[1] - a[1]);

    const sections = groups.map(([name, n]) => {
      const section = document.createElement("section");
      const title = document.createElement("h3");
      title.className = "group-title";
      const count = document.createElement("span");
      count.className = "group-count";
      count.textContent = n === 1 ? "1 image" : `${n} images`;
      title.append(name, count);
      const list = document.createElement("ul");
      list.className = "thumbs";
      ok.filter((r) => r.top[0].name === name)
        .sort((a, b) => b.top[0].probability - a.top[0].probability)
        .forEach((r) => list.append(thumbnail(r)));
      section.append(title, list);
      return section;
    });

    if (failed.length) {
      const section = document.createElement("section");
      const title = document.createElement("h3");
      title.className = "group-title";
      title.textContent = "Could not classify";
      const list = document.createElement("ul");
      list.className = "failed";
      failed.forEach((r) => {
        const li = document.createElement("li");
        li.textContent = `${r.filename}: ${r.error}`;
        list.append(li);
      });
      section.append(title, list);
      sections.push(section);
    }

    $("groups").replaceChildren(...sections);
    const classWord = groups.length === 1 ? "class" : "classes";
    $("batch-summary").textContent =
      `${ok.length} of ${items.length} images classified into ${groups.length} ${classWord}. ` +
      "Open an image for its top 3 classes.";
    show("result", false);
    show("batch", true);
  }

  async function post(url, formData) {
    show("empty", false);
    show("error", false);
    show("status", true);
    try {
      const response = await fetch(url, { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      return data;
    } catch (err) {
      show("result", false);
      show("batch", false);
      $("error").textContent = err.message;
      show("error", true);
      return null;
    } finally {
      show("status", false);
    }
  }

  async function classifyOne(formData, imageUrl) {
    const data = await post("/api/predict", formData);
    if (data) renderResult(data, imageUrl, false);
  }

  async function classifyFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setPressed(null);
    if (files.length === 1) {
      const form = new FormData();
      form.append("image", files[0]);
      classifyOne(form, URL.createObjectURL(files[0]));
      return;
    }
    if (files.length > maxBatch) {
      show("empty", false);
      show("result", false);
      show("batch", false);
      $("error").textContent = `Choose at most ${maxBatch} images at a time.`;
      show("error", true);
      return;
    }
    const form = new FormData();
    files.forEach((file) => form.append("images", file));
    const data = await post("/api/predict-batch", form);
    if (data) renderBatch(data, files.map((file) => URL.createObjectURL(file)));
  }

  upload.addEventListener("change", () => {
    classifyFiles(upload.files);
    upload.value = "";
  });

  $("back").addEventListener("click", () => {
    show("result", false);
    show("batch", true);
  });

  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, () => {
    dropzone.classList.remove("dragging");
  }));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    classifyFiles(event.dataTransfer.files);
  });

  sampleButtons.forEach((button) => button.addEventListener("click", () => {
    setPressed(button);
    const form = new FormData();
    form.append("sample", button.dataset.sample);
    classifyOne(form, button.querySelector("img").src);
  }));
})();
