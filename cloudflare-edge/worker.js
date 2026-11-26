const MAX_PHOTO_SIZE = 5 * 1024 * 1024;

const ALLOWED_TYPES = {
  "image/jpeg": "jpg",
  "image/png": "png",
  "image/webp": "webp",
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

async function authenticate(request, env) {
  const header = request.headers.get("Authorization") || "";
  const match = header.match(/^Bearer\s+(.+)$/i);
  if (!match || !env.FIREBASE_WEB_API_KEY) return null;

  const response = await fetch(
    "https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=" +
      encodeURIComponent(env.FIREBASE_WEB_API_KEY),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ idToken: match[1] }),
    }
  );
  if (!response.ok) return null;

  const data = await response.json();
  const user = data.users && data.users[0];
  return user && user.localId ? user.localId : null;
}

async function uploadPhoto(request, env, uid) {
  const contentType = (request.headers.get("Content-Type") || "")
    .split(";")[0].trim().toLowerCase();

  if (!ALLOWED_TYPES[contentType]) {
    return json({ error: "Formato nao permitido." }, 415);
  }

  const declaredSize = Number(request.headers.get("Content-Length") || 0);
  if (declaredSize > MAX_PHOTO_SIZE) {
    return json({ error: "Imagem excede 5 MB." }, 413);
  }

  const bytes = await request.arrayBuffer();
  if (bytes.byteLength === 0 || bytes.byteLength > MAX_PHOTO_SIZE) {
    return json({ error: "Tamanho de imagem invalido." }, 413);
  }

  const extension = ALLOWED_TYPES[contentType];
  const key = `profiles/${uid}/avatar.${extension}`;
  await env.PHOTOS.put(key, bytes, {
    httpMetadata: { contentType },
    customMetadata: { uid },
  });

  return json({
    success: true,
    photo_url: `${new URL(request.url).origin}/v1/profile/photo/${uid}`,
    content_type: contentType,
    size: bytes.byteLength,
  });
}

async function getPhoto(env, uid) {
  const prefix = `profiles/${uid}/avatar.`;
  for (const extension of ["jpg", "png", "webp"]) {
    const object = await env.PHOTOS.get(prefix + extension);
    if (object) {
      return new Response(object.body, {
        headers: {
          "Content-Type": object.httpMetadata?.contentType || "application/octet-stream",
          "Cache-Control": "private, max-age=300",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }
  }
  return json({ error: "Fotografia nao encontrada." }, 404);
}

function isPhotoRoute(pathname) {
  return pathname === "/v1/profile/photo" ||
    /^\/v1\/profile\/photo\/[^/]+$/.test(pathname);
}

async function proxyToPython(request, env) {
  const configuredOrigin = (env.ALPHATRAINER_API_ORIGIN || "").trim();
  if (!configuredOrigin) {
    return json({
      error: "API Python ainda nao ligada.",
      detail: "Configura ALPHATRAINER_API_ORIGIN com o URL HTTPS do túnel para o servidor AlphaTrainer.",
    }, 503);
  }

  let origin;
  try {
    origin = new URL(configuredOrigin);
  } catch {
    return json({ error: "ALPHATRAINER_API_ORIGIN invalido." }, 500);
  }

  if (origin.protocol !== "https:" || origin.username || origin.password) {
    return json({ error: "A origem da API tem de ser HTTPS e não pode conter credenciais." }, 500);
  }

  const incoming = new URL(request.url);
  const target = new URL(incoming.pathname + incoming.search, origin);
  const headers = new Headers(request.headers);
  headers.delete("Host");
  headers.set("X-Forwarded-Host", incoming.host);
  headers.set("X-Forwarded-Proto", "https");

  const init = {
    method: request.method,
    headers,
    redirect: "manual",
  };
  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = request.body;
  }

  const upstream = await fetch(target.toString(), init);
  const responseHeaders = new Headers(upstream.headers);
  responseHeaders.set("Cache-Control", "no-store");
  responseHeaders.set("X-Content-Type-Options", "nosniff");
  responseHeaders.delete("Set-Cookie");

  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: responseHeaders,
  });
}

export default {
  async fetch(request, env) {
    try {
      const url = new URL(request.url);

      if (request.method === "GET" && url.pathname === "/edge-health") {
        return json({
          service: "AlphaTrainer Cloudflare Edge",
          status: "ok",
          python_origin_configured: Boolean(env.ALPHATRAINER_API_ORIGIN),
          photo_storage_configured: Boolean(env.PHOTOS),
        });
      }

      if (isPhotoRoute(url.pathname)) {
        if (request.method !== "GET" && request.method !== "POST") {
          return json({ error: "Metodo nao permitido." }, 405);
        }
        const uid = await authenticate(request, env);
        if (!uid) return json({ error: "Autenticacao invalida." }, 401);

        if (request.method === "POST" && url.pathname === "/v1/profile/photo") {
          return await uploadPhoto(request, env, uid);
        }

        const match = url.pathname.match(/^\/v1\/profile\/photo\/([^/]+)$/);
        if (request.method === "GET" && match) {
          let requestedUid;
          try {
            requestedUid = decodeURIComponent(match[1]);
          } catch {
            return json({ error: "UID invalido." }, 400);
          }
          if (requestedUid !== uid) return json({ error: "Acesso negado." }, 403);
          return await getPhoto(env, uid);
        }
        return json({ error: "Rota nao encontrada." }, 404);
      }

      // All other routes are forwarded to the existing Flask API.
      // Firebase token validation, permissions, limits and model operations
      // remain enforced by cloud_api.py.
      return await proxyToPython(request, env);
    } catch {
      return json({ error: "Erro interno no gateway AlphaTrainer." }, 500);
    }
  },
};
