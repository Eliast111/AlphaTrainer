/* Cliente browser para AlphaTrainer Cloud. O token Firebase é fornecido pelo chamador;
   nunca é guardado em localStorage/sessionStorage por este módulo. */
(function (root) {
  "use strict";

  function createAlphaCloud(baseUrl, tokenProvider) {
    var base = String(baseUrl || "").replace(/\/$/, "");
    if (!/^https:\/\//i.test(base) && !/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(base)) {
      throw new Error("A API remota exige HTTPS.");
    }
    if (typeof tokenProvider !== "function") throw new TypeError("tokenProvider deve ser uma função.");

    async function request(path, options) {
      var token = await tokenProvider();
      if (!token) throw new Error("Inicia sessão para aceder à API AlphaTrainer.");
      options = options || {};
      options.headers = Object.assign({}, options.headers || {}, {
        "Authorization": "Bearer " + token,
        "Accept": "application/json"
      });
      var response = await fetch(base + path, options);
      if (!response.ok) {
        var message = "Erro HTTP " + response.status;
        try { message = (await response.json()).error || message; } catch (_) {}
        throw new Error(message);
      }
      return response;
    }

    function json(method, path, payload) {
      return request(path, {
        method: method,
        headers: { "Content-Type": "application/json" },
        body: payload === undefined ? undefined : JSON.stringify(payload)
      }).then(function (response) { return response.json(); });
    }

    return {
      listModels: function () { return json("GET", "/api/v1/models"); },
      createModel: function (name, layerSizes, options) {
        return json("POST", "/api/v1/models", Object.assign({ name: name, layer_sizes: layerSizes }, options || {}));
      },
      predict: function (name, inputs) {
        return json("POST", "/api/v1/models/" + encodeURIComponent(name) + "/predict", { inputs: inputs });
      },
      train: function (name, dataset, options) {
        return json("POST", "/api/v1/models/" + encodeURIComponent(name) + "/train", Object.assign({ dataset: dataset }, options || {}));
      },
      submitTrainJob: function (name, dataset, options) {
        return json("POST", "/api/v1/models/" + encodeURIComponent(name) + "/train-jobs", Object.assign({ dataset: dataset }, options || {}));
      },
      listJobs: function () { return json("GET", "/api/v1/jobs"); },
      getJob: function (jobId) {
        return json("GET", "/api/v1/jobs/" + encodeURIComponent(jobId));
      },
      cancelJob: function (jobId) {
        return json("DELETE", "/api/v1/jobs/" + encodeURIComponent(jobId));
      },
      evaluate: function (name, dataset) {
        return json("POST", "/api/v1/models/" + encodeURIComponent(name) + "/evaluate", { dataset: dataset });
      },
      deleteModel: function (name) {
        return json("DELETE", "/api/v1/models/" + encodeURIComponent(name));
      },
      exportAMF: async function (name) {
        var response = await request("/api/v1/models/" + encodeURIComponent(name) + "/export");
        return response.blob();
      },
      importAMF: function (name, file) {
        var form = new FormData();
        form.append("file", file, file.name || "model.amf");
        return request("/api/v1/models/" + encodeURIComponent(name) + "/import", {
          method: "POST", body: form
        }).then(function (response) { return response.json(); });
      }
    };
  }

  root.AlphaTrainerCloud = { create: createAlphaCloud };
})(typeof window !== "undefined" ? window : this);
