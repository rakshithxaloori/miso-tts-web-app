(function () {
  const form = document.querySelector("[data-generate-form]");
  if (!form) {
    return;
  }

  const textInput = form.querySelector("[data-text-file]");
  const audioInput = form.querySelector("[data-audio-file]");
  const submitButton = form.querySelector("[data-submit-button]");
  const clientAlert = document.getElementById("clientAlert");
  const dialog = document.getElementById("statusDialog");
  const dialogTitle = document.getElementById("statusTitle");
  const dialogMessage = document.getElementById("statusMessage");
  const statusStage = document.getElementById("statusStage");
  const statusElapsed = document.getElementById("statusElapsed");
  const statusHint = document.getElementById("statusHint");
  const statusDebug = document.getElementById("statusDebug");
  const statusSteps = document.getElementById("statusSteps");
  const dialogActions = dialog ? dialog.querySelector(".dialog-actions") : null;
  const resultPanel = document.querySelector("[data-result-panel]");
  const resultName = document.querySelector("[data-result-name]");
  const resultAudio = document.querySelector("[data-result-audio]");
  const resultDownload = document.querySelector("[data-result-download]");
  const allowedAudio = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"];
  const stageLabels = {
    queued: "Queued",
    loading_model: "Loading model",
    loading_audio: "Reading reference audio",
    generating_audio: "Generating audio",
    saving_output: "Saving WAV",
    complete: "Complete",
    error: "Error",
  };

  let submitting = false;
  let pollTimer = null;
  let elapsedTimer = null;
  let localStartedAt = 0;

  function fileExtension(input) {
    const file = input && input.files ? input.files[0] : null;
    if (!file) {
      return "";
    }
    const name = file.name.toLowerCase();
    const dotIndex = name.lastIndexOf(".");
    return dotIndex === -1 ? "" : name.slice(dotIndex);
  }

  function showInlineAlert(message, type) {
    if (!clientAlert) {
      return;
    }
    clientAlert.textContent = message;
    clientAlert.className = `alert alert-${type}`;
  }

  function setButtonLoading(isLoading) {
    if (!submitButton) {
      return;
    }
    submitButton.disabled = isLoading;
    submitButton.classList.toggle("is-loading", isLoading);
  }

  function setDialogMode(type) {
    if (!dialog || !dialogActions) {
      return;
    }
    dialog.classList.toggle("is-error", type === "danger");
    dialog.classList.toggle("is-complete", type === "success");
    dialogActions.hidden = type === "info";
  }

  function showDialog(title, message, type) {
    if (!dialog || !dialogTitle || !dialogMessage) {
      return;
    }
    setDialogMode(type);
    dialogTitle.textContent = title;
    dialogMessage.textContent = message;
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
  }

  function validateFiles() {
    if (!textInput.files || textInput.files.length === 0) {
      return "Choose a text file before generating.";
    }
    if (fileExtension(textInput) !== ".txt") {
      return "Text file must be a .txt file.";
    }
    if (!audioInput.files || audioInput.files.length === 0) {
      return "Choose a reference audio file before generating.";
    }
    if (!allowedAudio.includes(fileExtension(audioInput))) {
      return `Reference audio must be one of: ${allowedAudio.join(", ")}.`;
    }
    return "";
  }

  function formatElapsed(seconds) {
    const total = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(total / 60);
    const rest = total % 60;
    if (minutes === 0) {
      return `${rest}s`;
    }
    return `${minutes}m ${String(rest).padStart(2, "0")}s`;
  }

  function stageIndex(stage) {
    const steps = ["queued", "loading_model", "loading_audio", "generating_audio", "saving_output", "complete"];
    const index = steps.indexOf(stage);
    return index === -1 ? steps.length : index;
  }

  function updateSteps(activeStage, status) {
    if (!statusSteps) {
      return;
    }
    const activeIndex = stageIndex(activeStage);
    statusSteps.querySelectorAll("[data-step]").forEach((item) => {
      const itemStage = item.getAttribute("data-step");
      const itemIndex = stageIndex(itemStage);
      item.classList.remove("is-active", "is-complete", "is-error");
      if (status === "error" && itemStage === activeStage) {
        item.classList.add("is-error");
      } else if (status === "complete" || itemIndex < activeIndex) {
        item.classList.add("is-complete");
      } else if (itemStage === activeStage) {
        item.classList.add("is-active");
      }
    });
  }

  function updateDebugLog(logs) {
    if (!statusDebug) {
      return;
    }
    const recent = Array.isArray(logs) ? logs.slice(-8) : [];
    statusDebug.textContent = recent
      .map((entry) => `[${entry.at}] ${entry.stage}: ${entry.message}`)
      .join("\n");
  }

  function updateElapsed(seconds) {
    if (statusElapsed) {
      statusElapsed.textContent = formatElapsed(seconds);
    }
  }

  function startLocalElapsedTimer() {
    localStartedAt = Date.now();
    if (elapsedTimer) {
      clearInterval(elapsedTimer);
    }
    elapsedTimer = setInterval(() => {
      updateElapsed(Math.floor((Date.now() - localStartedAt) / 1000));
    }, 1000);
  }

  function stopTimers() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    if (elapsedTimer) {
      clearInterval(elapsedTimer);
      elapsedTimer = null;
    }
  }

  function finishRequest() {
    submitting = false;
    form.removeAttribute("aria-busy");
    setButtonLoading(false);
    stopTimers();
  }

  function applyJobStatus(job) {
    const label = stageLabels[job.stage] || job.stage || "Running";
    if (statusStage) {
      statusStage.textContent = label;
    }
    updateElapsed(job.elapsed_seconds);
    updateSteps(job.stage, job.status);
    updateDebugLog(job.logs);

    if (job.stage === "loading_model" && statusHint) {
      statusHint.textContent = "First run downloads a 32.8 GB checkpoint. The terminal shows exact Hugging Face download progress.";
    }

    if (job.status === "complete") {
      showDialog("Audio ready", job.message || "Audio generated successfully.", "success");
      showInlineAlert(job.message || "Audio generated successfully.", "success");
      if (resultPanel && resultAudio && resultDownload) {
        resultPanel.classList.remove("hidden");
        resultAudio.src = job.result_url;
        resultDownload.href = job.result_url;
      }
      if (resultName && job.result_name) {
        resultName.textContent = job.result_name;
      }
      finishRequest();
      return true;
    }

    if (job.status === "error") {
      const message = job.error || job.message || "Generation failed.";
      showDialog("Generation failed", message, "danger");
      showInlineAlert(message, "danger");
      finishRequest();
      return true;
    }

    showDialog(label, job.message || "Working.", "info");
    return false;
  }

  async function pollJob(statusUrl) {
    try {
      const response = await fetch(statusUrl, { headers: { Accept: "application/json" } });
      const job = await response.json();
      if (!response.ok || !job.ok) {
        throw new Error(job.error || "Could not read job status.");
      }
      if (!applyJobStatus(job)) {
        pollTimer = setTimeout(() => pollJob(statusUrl), 2000);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      showDialog("Status update failed", message, "danger");
      showInlineAlert(message, "danger");
      finishRequest();
    }
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    if (submitting) {
      return;
    }

    const validationMessage = validateFiles();
    if (validationMessage) {
      showInlineAlert(validationMessage, "danger");
      showDialog("Check your files", validationMessage, "danger");
      updateSteps("queued", "error");
      return;
    }

    submitting = true;
    form.setAttribute("aria-busy", "true");
    setButtonLoading(true);
    updateElapsed(0);
    updateSteps("queued", "running");
    updateDebugLog([]);
    startLocalElapsedTimer();
    showInlineAlert("Generation job submitted. Keep this tab open while status updates appear.", "info");
    showDialog("Submitting job", "Saving uploads and starting a background generation job.", "info");

    try {
      const response = await fetch(form.action, {
        method: "POST",
        body: new FormData(form),
        headers: {
          Accept: "application/json",
          "X-Requested-With": "fetch",
        },
      });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || "Generation request failed.");
      }
      showInlineAlert(`Job ${payload.job_id.slice(0, 8)} started. Polling live status.`, "info");
      await pollJob(payload.status_url);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      showDialog("Generation failed", message, "danger");
      showInlineAlert(message, "danger");
      updateSteps("queued", "error");
      finishRequest();
    }
  });
})();
