// Sends an upload or a sample galaxy to /api/predict and shows the result.
(() => {
  const $ = (id) => document.getElementById(id);
  const upload = $("upload");
  const dropzone = $("dropzone");
  const sampleButtons = document.querySelectorAll(".sample");

  const show = (id, visible) => { $(id).hidden = !visible; };
  const percent = (p) => (p * 100).toFixed(1) + "%";

  function setPressed(button) {
    sampleButtons.forEach((b) => b.setAttribute("aria-pressed", b === button ? "true" : "false"));
  }

  function renderResult(data, imageUrl) {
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
    show("result", true);
  }

  async function classify(formData, imageUrl) {
    show("empty", false);
    show("error", false);
    show("status", true);
    try {
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      renderResult(data, imageUrl);
    } catch (err) {
      show("result", false);
      $("error").textContent = err.message;
      show("error", true);
    } finally {
      show("status", false);
    }
  }

  function classifyFile(file) {
    if (!file) return;
    setPressed(null);
    const form = new FormData();
    form.append("image", file);
    classify(form, URL.createObjectURL(file));
  }

  upload.addEventListener("change", () => classifyFile(upload.files[0]));

  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, () => {
    dropzone.classList.remove("dragging");
  }));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    classifyFile(event.dataTransfer.files[0]);
  });

  sampleButtons.forEach((button) => button.addEventListener("click", () => {
    setPressed(button);
    const form = new FormData();
    form.append("sample", button.dataset.sample);
    classify(form, button.querySelector("img").src);
  }));
})();
