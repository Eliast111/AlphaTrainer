(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const status = $("status");
  let auth = null;
  let api = null;
  let busy = false;
  const apiBaseMeta = document.querySelector('meta[name="alpha-api-base"]');
  const apiBase = ((apiBaseMeta && apiBaseMeta.content) || window.location.origin).replace(/\/$/, "");
  let modelNames = [];
  let jobsTimer = null;

  function message(text, kind) {
    status.textContent = String(text);
    status.className = "notice" + (kind ? " " + kind : "");
  }
  function setBusy(value) {
    busy = value;
    document.querySelectorAll("button").forEach((button) => {
      button.disabled = value;
    });
  }
  async function action(label, fn) {
    if (busy) return;
    setBusy(true);
    message(label);
    try {
      const result = await fn();
      // Preserve mensagens específicas apresentadas pela operação (ex.: contagem de modelos).
      if (status.textContent === label) message("Concluído.", "success");
      return result;
    } catch (error) {
      message(error && error.message ? error.message : "Ocorreu um erro.", "error");
    } finally {
      setBusy(false);
    }
  }
  function selectedModel() {
    const name = $("model-select").value;
    if (!name) throw new Error("Seleciona primeiro um modelo cloud.");
    return name;
  }
  function parseDataset() {
    let dataset;
    try { dataset = JSON.parse($("dataset").value); }
    catch (_) { throw new Error("O dataset não contém JSON válido."); }
    if (!Array.isArray(dataset) || !dataset.length) throw new Error("O dataset deve ser uma lista de amostras.");
    return dataset;
  }
  function updateDashboardStats(jobs) {
    const safeJobs = Array.isArray(jobs) ? jobs : [];
    $("stat-models").textContent = String(modelNames.length);
    $("stat-running").textContent = String(safeJobs.filter((job) => job.status === "queued" || job.status === "running").length);
    $("stat-completed").textContent = String(safeJobs.filter((job) => job.status === "completed").length);
  }
  function renderRecentModels() {
    const list = $("recent-model-list");
    if (!list) return;
    list.replaceChildren();
    if (!modelNames.length) {
      list.className = "empty";
      list.textContent = "Ainda não existem modelos cloud nesta conta.";
      return;
    }
    list.className = "";
    modelNames.slice(-5).reverse().forEach((name) => {
      const row = document.createElement("div");
      row.className = "model";
      const title = document.createElement("strong");
      title.textContent = name;
      const select = document.createElement("button");
      select.type = "button";
      select.className = "secondary";
      select.textContent = "Selecionar";
      select.addEventListener("click", () => { $("model-select").value = name; });
      row.append(title, document.createTextNode(" "), select);
      list.appendChild(row);
    });
  }
  function renderJobs(jobs) {
    updateDashboardStats(jobs);
    const list = $("jobs-list");
    list.replaceChildren();
    if (!Array.isArray(jobs) || !jobs.length) {
      list.textContent = "Ainda não existem tarefas de treino.";
      return;
    }
    jobs.forEach((job) => {
      const row = document.createElement("div");
      row.className = "model";
      const heading = document.createElement("strong");
      heading.textContent = (job.model_name || "Modelo") + " · " + (job.status || "desconhecido");
      const details = document.createElement("div");
      details.className = "muted";
      details.textContent = "ID: " + String(job.id || "") + (job.created_at ? " · Criada: " + new Date(job.created_at * 1000).toLocaleString() : "");
      row.append(heading, details);
      if (job.status === "running" || job.status === "completed") {
        const progress = document.createElement("div");
        const percent = Math.max(0, Math.min(100, Number(job.progress || 0)));
        progress.textContent = "Progresso: " + percent.toFixed(1) + "% (" + Number(job.current_step || 0) + "/" + Number(job.total_steps || 0) + ")";
        row.appendChild(progress);
      }
      if (job.error) {
        const error = document.createElement("div");
        error.textContent = "Erro: " + job.error;
        row.appendChild(error);
      } else if (job.result) {
        const result = document.createElement("div");
        result.textContent = "Resultado: " + JSON.stringify(job.result);
        row.appendChild(result);
      }
      if (job.status === "queued" || job.status === "running") {
        const cancel = document.createElement("button");
        cancel.className = "danger";
        cancel.textContent = job.status === "running" ? "Pedir cancelamento" : "Cancelar tarefa";
        cancel.addEventListener("click", () => action("A cancelar tarefa...", async () => {
          await api.cancelJob(job.id);
          await refreshJobs();
        }));
        row.appendChild(cancel);
      }
      list.appendChild(row);
    });
  }
  async function refreshJobs(showMessage) {
    if (!api) return;
    const result = await api.listJobs();
    renderJobs(result.jobs || []);
    if (showMessage) message("Tarefas atualizadas.", "success");
    return result.jobs || [];
  }
  async function refreshModels() {
    const result = await api.listModels();
    modelNames = Array.isArray(result.models) ? result.models : [];
    const select = $("model-select");
    const previous = select.value;
    select.replaceChildren();
    if (!modelNames.length) {
      const option = document.createElement("option");
      option.value = ""; option.textContent = "Sem modelos";
      select.appendChild(option);
    } else {
      modelNames.forEach((name) => {
        const option = document.createElement("option");
        option.value = name; option.textContent = name;
        select.appendChild(option);
      });
      if (modelNames.includes(previous)) select.value = previous;
    }
    const list = $("model-list");
    list.replaceChildren();
    if (!modelNames.length) {
      list.textContent = "Ainda não existem modelos cloud.";
    } else {
      modelNames.forEach((name) => {
        const row = document.createElement("div");
        row.className = "model";
        row.textContent = name;
        list.appendChild(row);
      });
    }
    $("stat-models").textContent = String(modelNames.length);
    renderRecentModels();
    message(
      modelNames.length
        ? "Modelos atualizados: " + modelNames.length + " encontrado(s)."
        : "Modelos atualizados: nenhum modelo cloud encontrado nesta conta.",
      "success"
    );
    return modelNames;
  }
  async function initialize() {
    try {
      const response = await fetch(apiBase + "/api/v1/public-config", {cache: "no-store"});
      const config = await response.json();
      if (!response.ok) throw new Error(config.error || "Configuração Firebase indisponível.");
      if (!window.firebase || !window.AlphaTrainerCloud) {
        throw new Error("As bibliotecas Firebase ou AlphaTrainer não carregaram.");
      }
      const app = firebase.initializeApp(config.firebase);
      auth = app.auth();
      api = window.AlphaTrainerCloud.create(apiBase, () => {
        return auth.currentUser ? auth.currentUser.getIdToken() : null;
      });
      $("auth-panel").classList.remove("hidden");
      auth.onAuthStateChanged(async (user) => {
        $("auth-panel").classList.toggle("hidden", !!user);
        $("cloud-panel").classList.toggle("hidden", !user);
        if (!user) {
          if (jobsTimer) clearInterval(jobsTimer);
          jobsTimer = null;
          $("jobs-list").textContent = "Inicia sessão para consultar tarefas.";
          $("account-label").textContent = "Sessão terminada";
          $("top-account").textContent = "Sessão não iniciada";
          $("stat-models").textContent = "—";
          $("stat-running").textContent = "—";
          $("stat-completed").textContent = "—";
          api = window.AlphaTrainerCloud.create(apiBase, () => null);
          message("Inicia sessão para gerir os teus modelos.");
          return;
        }
        $("account-label").textContent = user.email || "Conta autenticada";
        $("top-account").textContent = user.email || "Conta autenticada";
        api = window.AlphaTrainerCloud.create(apiBase, () => user.getIdToken());
        try {
          await refreshModels();
          await refreshJobs(false);
          if (jobsTimer) clearInterval(jobsTimer);
          jobsTimer = setInterval(() => refreshJobs(false).catch(() => {}), 5000);
          message("Sessão iniciada. Modelos e tarefas cloud atualizados.", "success");
        } catch (error) {
          message(error.message || "Não foi possível carregar os modelos.", "error");
        }
      });
      message("Firebase pronto. Inicia sessão.");
    } catch (error) {
      message(error.message || "Não foi possível iniciar a interface cloud.", "error");
    }
  }

  $("login").addEventListener("click", () => action("A iniciar sessão...", async () => {
    await auth.signInWithEmailAndPassword($("email").value.trim(), $("password").value);
  }));
  $("register").addEventListener("click", () => action("A criar conta...", async () => {
    const credential = await auth.createUserWithEmailAndPassword($("email").value.trim(), $("password").value);
    const displayName = $("display-name").value.trim();
    if (displayName) await credential.user.updateProfile({displayName});
  }));
  $("reset-password").addEventListener("click", () => action("A enviar recuperação...", async () => {
    const email = $("email").value.trim();
    if (!email) throw new Error("Indica primeiro o teu e-mail.");
    await auth.sendPasswordResetEmail(email);
  }));
  $("logout").addEventListener("click", () => action("A terminar sessão...", () => auth.signOut()));
  $("refresh").addEventListener("click", () => action("A atualizar modelos...", refreshModels));
  $("refresh-jobs").addEventListener("click", () => action("A atualizar tarefas...", () => refreshJobs(true)));
  $("create-model").addEventListener("click", () => action("A criar modelo...", async () => {
    const name = $("new-name").value.trim();
    const sizes = $("architecture").value.split(",").map((v) => Number(v.trim()));
    if (!name || sizes.length < 2 || sizes.some((v) => !Number.isInteger(v) || v < 1)) {
      throw new Error("Indica um nome e uma arquitetura válida.");
    }
    await api.createModel(name, sizes, {activation: $("activation").value});
    await refreshModels();
    $("model-select").value = name;
  }));
  $("predict").addEventListener("click", () => action("A executar previsão...", async () => {
    const values = $("prediction-inputs").value.split(",").map((v) => Number(v.trim()));
    if (!values.length || values.some((v) => !Number.isFinite(v))) throw new Error("Entradas numéricas inválidas.");
    const result = await api.predict(selectedModel(), values);
    $("prediction-result").textContent = JSON.stringify(result.result);
    $("prediction-result").classList.remove("hidden");
  }));
  $("train").addEventListener("click", () => action("A treinar modelo...", async () => {
    const epochs = Number($("epochs").value);
    if (!Number.isInteger(epochs) || epochs < 1 || epochs > 100) throw new Error("As épocas devem estar entre 1 e 100.");
    const result = await api.submitTrainJob(selectedModel(), parseDataset(), {
      epochs, batch_size: 1, shuffle: true, seed: 42,
      optimizer: {type: "adam", learning_rate: 0.001}
    });
    $("training-result").textContent = "Tarefa enviada: " + result.job.id + " (" + result.job.status + "). O treino continua na cloud.";
    $("training-result").classList.remove("hidden");
    await refreshJobs(false);
  }));
  $("evaluate").addEventListener("click", () => action("A avaliar modelo...", async () => {
    const result = await api.evaluate(selectedModel(), parseDataset());
    $("training-result").textContent = JSON.stringify(result.evaluation);
    $("training-result").classList.remove("hidden");
  }));
  $("export-amf").addEventListener("click", () => action("A exportar modelo AMF...", async () => {
    const name = selectedModel();
    const blob = await api.exportAMF(name);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = name + ".amf";
    document.body.appendChild(link); link.click(); link.remove();
    URL.revokeObjectURL(url);
  }));
  $("import-amf").addEventListener("click", () => action("A importar modelo AMF...", async () => {
    const name = $("amf-name").value.trim();
    const file = $("amf-file").files[0];
    if (!name || !file) throw new Error("Indica o nome e escolhe um ficheiro AMF.");
    await api.importAMF(name, file);
    await refreshModels();
    $("model-select").value = name;
  }));
  $("delete-model").addEventListener("click", () => action("A eliminar modelo...", async () => {
    const name = selectedModel();
    if (!window.confirm("Eliminar permanentemente o modelo " + name + "?")) return;
    await api.deleteModel(name);
    await refreshModels();
  }));

  initialize();
})();
